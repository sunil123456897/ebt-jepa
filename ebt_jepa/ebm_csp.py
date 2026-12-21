"""
Brick B: Neural-Guided IRED Energy-Based CSP & Resource-Scheduling Planner (`ebt_jepa/ebm_csp.py`).

Solves global non-Horn combinatorial + continuous-constraint optimization problems where
BOTH autoregressive LLMs (`AR / CoT`) AND deterministic Horn forward-chaining (`Cosine-FC`)
are physically blind: **Weighted Datacenter Resource-Scheduling / Frustrated Potts CSP**,
**Generalized Assignment (GAP)** (2D slot-dependent resource weights), and **Quadratic
Assignment (QAP)**:
  - Hard conflict edges `A_hard` (`c_u != c_v`, 0 violations required)
  - Hard forbidden-slot barriers `M_forb` (0 violations required)
  - Hard continuous server/slot capacity limits `sum_{u: c_u=c} w_{u,c} <= cap_c` (supporting
    both 1D weights `(N,)` and 2D slot-dependent weights `(N, K)`)
  - Continuous soft unary preferences `U in R^{N x K}` + quadratic rack-distance
    communication cost `0.5 * sum_{u,v} A_comm[u,v] * D_rack[c_u, c_v]` (or soft affinity
    `A_aff` when `D_rack = 1 - I`)

Architecture (Size-Invariant, Node-Permutation-Equivariant, Label-Free):
  1. **Differentiable Physical Hamiltonian on the Simplex `Delta^{N x K}`:**
       `E_hard_exact(P) = 0.5 * <P, A_hard P> + <M_forb, P> + sum_c ReLU(sum_u w_{u,c} P_{u,c} - cap_c - 1e-5)`
       Physics unroll differentiates a smooth L2 capacity barrier `0.5 * sum_c ReLU(load_c - cap_c)^2`
       (scaled by `2.5` in `g_hard`), with optional dimensionless scale normalization and underflow
       balancing for exact-assignment problems (e.g. QAP).
       `E_soft(P) = <U, P> + 0.5 * Tr(P^T A_comm P D_rack)`
  2. **Pure Physics RMS Heavy-Ball IRED-EBM (`solve_csp_physics_ired`, `0` params):**
     Via Negativa zero-parameter baseline running `M` parallel GPU-batched annealed Langevin
     RMS-normalized heavy-ball momentum + weight-decay trajectories on the simplex.
  3. **Fast Sync-Free Vectorized GPU Polish (`_vectorized_polish_replicas`):**
     O(1)-launch-per-round steepest-descent 1-opt + all-pairs 2-swap on top-R replicas with
     strict lexicographic feasibility-first acceptance.
  4. **Learned Neural-Guided IRED-EBM:**
     - `NeuralEnergyCSPPlanner` (v1, ~336K params, kept backwards-compatible for Phase 13/17 checkpoints).
     - `NeuralEnergyCSPPlannerV2` (v2, ~410K params, capacity- and `D_rack`-topology-aware GNN
       with dimensionless scale-invariant features and 2D weight support).
  5. **Hybrid Exact Warm-Start (`solve_csp_cpsat_warmstart`):**
     Lazy-import OR-Tools CP-SAT bridge seeding `model.add_hint(...)` from Brick B.
  6. **Brick V -> Brick B Cognitive Bridge (`derive_forbidden_mask_from_memory`):**
     Queries `EditableVSAMemory` to derive dynamic forbidden-slot barriers from natural facts
     & Horn rules before solving the global schedule.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import random
import time
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class WeightedCSPInstance:
    """Weighted Frustrated Resource-Scheduling / k-Coloring CSP."""

    A_hard: torch.Tensor              # (N, N) symmetric binary hard conflict adjacency (0 diag)
    A_aff: torch.Tensor               # (N, N) symmetric non-neg pairwise soft coupling weights (0 diag)
    M_forb: torch.Tensor              # (N, K) binary forbidden-slot mask (1 = forbidden)
    U: torch.Tensor                   # (N, K) continuous soft unary slot cost (>= 0)
    weights: torch.Tensor | None = None  # Optional (N,) or (N, K) continuous task weights for capacity
    cap: torch.Tensor | None = None      # Optional (K,) hard continuous capacity limit per slot
    D_rack: torch.Tensor | None = None   # Optional (K, K) pairwise slot distance matrix (defaults to 1 - I)
    planted: list[int] | None = None
    node_names: list[str] | None = None
    slot_names: list[str] | None = None

    @property
    def n_nodes(self) -> int:
        return int(self.U.shape[0])

    @property
    def n_slots(self) -> int:
        return int(self.U.shape[1])

    def effective_tensors(self, device: str | torch.device | None = None) -> tuple[torch.Tensor, ...]:
        dev = self.U.device if device is None else torch.device(device)
        N, K = self.n_nodes, self.n_slots
        Ah = self.A_hard.to(dev)
        Ac = self.A_aff.to(dev)
        Mf = self.M_forb.to(dev)
        Ut = self.U.to(dev)
        if self.weights is None:
            wt = torch.ones(N, dtype=torch.float32, device=dev)
        else:
            wt = self.weights.to(dev, dtype=torch.float32)
            if wt.ndim == 2:
                if wt.shape != (N, K):
                    raise ValueError(f"Expected 2D weights of shape ({N}, {K}), got {tuple(wt.shape)}")
            elif wt.ndim == 1:
                if wt.shape != (N,):
                    raise ValueError(f"Expected 1D weights of shape ({N},), got {tuple(wt.shape)}")
            else:
                raise ValueError(f"Expected 1D or 2D weights, got shape {tuple(wt.shape)}")
        # If cap is omitted, disable capacity barrier by setting cap > max possible total weight
        if self.cap is not None:
            capt = self.cap.to(dev, dtype=torch.float32)
        else:
            total_w = float(wt.max(dim=-1).values.sum().item()) if wt.ndim == 2 else float(wt.sum().item())
            capt = torch.full((K,), total_w + 1.0, dtype=torch.float32, device=dev)
        if self.D_rack is not None:
            Dt = self.D_rack.to(dev, dtype=torch.float32)
        else:
            Dt = 1.0 - torch.eye(K, dtype=torch.float32, device=dev)
        return Ah, Ac, Mf, Ut, wt, capt, Dt

    def to(self, device: str | torch.device) -> "WeightedCSPInstance":
        return WeightedCSPInstance(
            A_hard=self.A_hard.to(device),
            A_aff=self.A_aff.to(device),
            M_forb=self.M_forb.to(device),
            U=self.U.to(device),
            weights=None if self.weights is None else self.weights.to(device),
            cap=None if self.cap is None else self.cap.to(device),
            D_rack=None if self.D_rack is None else self.D_rack.to(device),
            planted=self.planted,
            node_names=self.node_names,
            slot_names=self.slot_names,
        )


@dataclass
class CSPSolution:
    """Verified discrete CSP assignment + exact physical Hamiltonian metrics."""

    assignment: list[int]
    hard_violations: float
    soft_cost: float
    feasible: bool
    latency_ms: float
    method: str
    extra: dict[str, Any] | None = None


def generate_weighted_csp(
    n_nodes: int,
    *,
    n_slots: int = 4,
    avg_hard_deg: float = 4.5,
    avg_aff_deg: float = 5.0,
    forb_prob: float = 0.20,
    cap_slack: float | None = 1.08,
    use_rack_distance: bool = True,
    seed: int = 0,
) -> WeightedCSPInstance:
    """
    Generate a guaranteed-satisfiable (planted) Weighted Datacenter Resource-Scheduling CSP:
      - Continuous task resource weights `w_u in [0.5, 3.0]`
      - Tight per-slot capacity `cap_c = max_slot_load(planted) * cap_slack` (when `cap_slack is not None`)
      - Hard conflict edges `A_hard` (`c_u != c_v`) + hard forbidden slots `M_forb`
      - Continuous unary slot costs `U in [0, 2]` + quadratic rack-distance communication
        cost `A_aff[u, v] * |c_u - c_v| / (K - 1)` (uncorrelated with `planted` so `planted`
        is feasible but far from soft-optimal!).
    """
    rng = random.Random(int(seed))
    n, k = int(n_nodes), int(n_slots)
    planted = [i % k for i in range(n)]
    rng.shuffle(planted)

    weights = torch.tensor([rng.uniform(0.5, 3.0) for _ in range(n)], dtype=torch.float32)
    cap = None
    if cap_slack is not None:
        loads = [sum(float(weights[u]) for u in range(n) if planted[u] == c) for c in range(k)]
        cap = torch.tensor([max(loads) * float(cap_slack)] * k, dtype=torch.float32)

    A_hard = torch.zeros((n, n), dtype=torch.float32)
    cands = [(u, v) for u in range(n) for v in range(u + 1, n) if planted[u] != planted[v]]
    rng.shuffle(cands)
    n_hard = min(len(cands), int(round(n * float(avg_hard_deg) / 2.0)))
    for u, v in cands[:n_hard]:
        A_hard[u, v] = 1.0
        A_hard[v, u] = 1.0

    A_aff = torch.zeros((n, n), dtype=torch.float32)
    aff_cands = [(u, v) for u in range(n) for v in range(u + 1, n)]
    rng.shuffle(aff_cands)
    n_aff = min(len(aff_cands), int(round(n * float(avg_aff_deg) / 2.0)))
    for u, v in aff_cands[:n_aff]:
        w_e = rng.uniform(0.5, 2.0)
        A_aff[u, v] = w_e
        A_aff[v, u] = w_e

    M_forb = torch.zeros((n, k), dtype=torch.float32)
    for u in range(n):
        if rng.random() < float(forb_prob):
            opts = [c for c in range(k) if c != planted[u]]
            M_forb[u, rng.choice(opts)] = 1.0

    U = torch.tensor([[rng.uniform(0.0, 2.0) for _ in range(k)] for _ in range(n)], dtype=torch.float32)
    if use_rack_distance:
        idx = torch.arange(k, dtype=torch.float32)
        D_rack = (idx.unsqueeze(0) - idx.unsqueeze(1)).abs() / max(1.0, float(k - 1))
    else:
        D_rack = 1.0 - torch.eye(k, dtype=torch.float32)

    return WeightedCSPInstance(
        A_hard=A_hard,
        A_aff=A_aff,
        M_forb=M_forb,
        U=U,
        weights=weights,
        cap=cap,
        D_rack=D_rack,
        planted=planted,
        node_names=[f"T{u}" for u in range(n)],
        slot_names=[f"S{c}" for c in range(k)],
    )


def _expand_weights(weights: torch.Tensor, P: torch.Tensor) -> torch.Tensor:
    """
    Aligns 1D/batched `(..., N)` or 2D/batched `(..., N, K)` weights with `P: (..., N, K)`
    for broadcastable `(w_mat * P).sum(dim=-2)` load computation.
    """
    N, K = P.shape[-2], P.shape[-1]
    if weights.ndim == 1:
        if weights.shape[0] != N:
            raise ValueError(f"Expected weights len {N}, got {tuple(weights.shape)}")
        return weights.unsqueeze(-1)
    if weights.ndim == P.ndim:
        if weights.shape[-2] != N or (weights.shape[-1] != K and weights.shape[-1] != 1):
            raise ValueError(f"Incompatible weights shape {tuple(weights.shape)} for P {tuple(P.shape)}")
        return weights
    if weights.ndim == 2 and weights.shape == (N, K):
        if P.ndim == 2 or weights.shape[0] != P.shape[0]:
            return weights
        # Ambiguous only when P is 3D with M == N == K; treat as (N, K) slot-dependent weights
        return weights
    if weights.shape[-1] == N:
        return weights.unsqueeze(-1)
    raise ValueError(f"Cannot align weights shape {tuple(weights.shape)} with P shape {tuple(P.shape)}")


def _weights_to_nk(weights: torch.Tensor, n_nodes: int, n_slots: int) -> torch.Tensor:
    """Returns `(N, K)` float32 tensor from `(N,)` or `(N, K)` weights."""
    if weights.ndim == 1:
        return weights.unsqueeze(-1).expand(n_nodes, n_slots)
    if weights.ndim == 2 and weights.shape == (n_nodes, n_slots):
        return weights
    if weights.ndim == 2 and weights.shape == (n_nodes, 1):
        return weights.expand(n_nodes, n_slots)
    raise ValueError(f"Expected weights of shape ({n_nodes},) or ({n_nodes}, {n_slots}), got {tuple(weights.shape)}")


def _weights_to_bnk(weights: torch.Tensor | None, B: int, N: int, K: int, *, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    """Returns `(B, N, K)` tensor from `None`, `(B, N)`, `(B, N, 1)`, or `(B, N, K)` weights."""
    if weights is None:
        return torch.ones((B, N, K), dtype=dtype, device=device)
    wt = weights.to(device=device, dtype=dtype)
    if wt.ndim == 2 and wt.shape == (B, N):
        return wt.unsqueeze(-1).expand(B, N, K)
    if wt.ndim == 3 and wt.shape == (B, N, 1):
        return wt.expand(B, N, K)
    if wt.ndim == 3 and wt.shape == (B, N, K):
        return wt
    if wt.ndim == 1 and wt.shape == (N,):
        return wt.view(1, N, 1).expand(B, N, K)
    if wt.ndim == 2 and wt.shape == (N, K):
        return wt.unsqueeze(0).expand(B, N, K)
    raise ValueError(f"Cannot convert weights shape {tuple(weights.shape)} to ({B}, {N}, {K})")


def _auto_balance_underflow(wt: torch.Tensor, capt: torch.Tensor, balance_underflow: float | None) -> float:
    if balance_underflow is not None:
        return float(balance_underflow)
    if wt.ndim == 1 or (wt.ndim == 2 and float((wt - wt[:, :1]).abs().max().item()) <= 1e-6):
        w_sum = float((wt[:, 0] if wt.ndim == 2 else wt).sum().item())
        c_sum = float(capt.sum().item())
        if c_sum > 0.0 and abs(w_sum - c_sum) <= 1e-3 * max(1.0, c_sum):
            return 0.35
    return 0.0


def evaluate_csp_batch_probs(
    P: torch.Tensor,          # (..., N, K) soft probabilities or one-hot
    A_hard: torch.Tensor,     # (..., N, N) or (N, N)
    A_aff: torch.Tensor,      # (..., N, N) or (N, N)
    M_forb: torch.Tensor,     # (..., N, K) or (N, K)
    U: torch.Tensor,          # (..., N, K) or (N, K)
    weights: torch.Tensor | None = None,  # (..., N), (..., N, K), (N,), or (N, K)
    cap: torch.Tensor | None = None,      # (..., K) or (K,)
    D_rack: torch.Tensor | None = None,   # (K, K)
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Exact differentiable Hamiltonian (L1 capacity overflow):
      - `E_hard`: edge conflicts + forbidden violations + L1 capacity excess (`0.0` iff feasible!)
      - `E_soft`: unary slot costs + quadratic rack-distance communication cost (`>= 0.0`)
    Supports both 1D task weights `(..., N)` and 2D slot-dependent weights `(..., N, K)`.
    Note: `_physics_ired_unroll` uses a smooth L2 capacity barrier gradient during optimization.
    """
    K = P.shape[-1]
    AhP = torch.matmul(A_hard, P)
    AcP = torch.matmul(A_aff, P)
    e_edge = 0.5 * (P * AhP).sum(dim=(-2, -1))
    e_forb = (M_forb * P).sum(dim=(-2, -1))
    if weights is not None and cap is not None:
        w_mat = _expand_weights(weights.to(device=P.device, dtype=P.dtype), P)
        cap_t = cap.to(device=P.device, dtype=P.dtype)
        load = (w_mat * P).sum(dim=-2)  # (..., K)
        e_cap = F.relu(load - cap_t - 1e-5).sum(dim=-1)
    else:
        e_cap = torch.zeros_like(e_edge)
    e_hard = e_edge + e_forb + e_cap

    if D_rack is None:
        Dt = 1.0 - torch.eye(K, dtype=P.dtype, device=P.device)
    else:
        Dt = D_rack.to(device=P.device, dtype=P.dtype)
    PD = torch.matmul(P, Dt)
    e_soft = (U * P).sum(dim=(-2, -1)) + 0.5 * (PD * AcP).sum(dim=(-2, -1))
    return e_hard, e_soft


@torch.no_grad()
def evaluate_discrete_assignment(
    inst: WeightedCSPInstance,
    assignment: list[int] | torch.Tensor,
) -> tuple[float, float]:
    """Exact discrete physical verification of `(hard_violations_total, soft_cost)`."""
    Ah, Ac, Mf, Ut, wt, capt, Dt = inst.effective_tensors()
    c = torch.as_tensor(assignment, dtype=torch.long, device=Ut.device).view(-1)
    P_oh = F.one_hot(c, num_classes=inst.n_slots).float()
    eh, es = evaluate_csp_batch_probs(P_oh, Ah, Ac, Mf, Ut, wt, capt, Dt)
    return float(eh.item()), float(es.item())


# ----------------------------------------------------------------------
# Size-Invariant, Node-Permutation-Equivariant Neural EBM / JEPA Field
# ----------------------------------------------------------------------
class _EquivariantCSPLayer(nn.Module):
    """
    Coupled `(Node, Slot)` graph-size-invariant message-passing layer:
      - Degree-normalized message passing over `A_hard` and `A_comm`
      - Cross-slot context pooling (`mean` and `max` over the `K` slots of each node)
    Strictly zero node positional IDs -> exact zero-shot transfer from `N=10..14` to `N=24..64`!
    """

    def __init__(self, d_hid: int):
        super().__init__()
        self.d_hid = int(d_hid)
        self.lin = nn.Linear(5 * d_hid, d_hid)
        self.norm = nn.LayerNorm(d_hid)
        self.ff = nn.Sequential(
            nn.Linear(d_hid, 2 * d_hid),
            nn.GELU(),
            nn.Linear(2 * d_hid, d_hid),
        )
        self.norm2 = nn.LayerNorm(d_hid)

    def forward(
        self,
        h: torch.Tensor,           # (BM, N, K, D)
        A_hard_norm: torch.Tensor, # (BM, N, N)
        A_comm_norm: torch.Tensor, # (BM, N, N)
    ) -> torch.Tensor:
        BM, N, K, D = h.shape
        h_flat = h.reshape(BM, N, K * D)
        m_hard = torch.bmm(A_hard_norm, h_flat).reshape(BM, N, K, D)
        m_comm = torch.bmm(A_comm_norm, h_flat).reshape(BM, N, K, D)
        s_mean = h.mean(dim=2, keepdim=True).expand(-1, -1, K, -1)
        s_max = h.max(dim=2, keepdim=True).values.expand(-1, -1, K, -1)

        cat = torch.cat([h, m_hard, m_comm, s_mean, s_max], dim=-1)
        h = self.norm(h + F.gelu(self.lin(cat)))
        h = self.norm2(h + self.ff(h))
        return h


def _physics_ired_unroll(
    z_init: torch.Tensor,  # (BM, N, K)
    Ah: torch.Tensor,      # (BM, N, N)
    Ac: torch.Tensor,      # (BM, N, N)
    Mf: torch.Tensor,      # (BM, N, K)
    Ut: torch.Tensor,      # (BM, N, K)
    wt: torch.Tensor,      # (BM, N, 1) or (BM, N, K)
    capt: torch.Tensor,    # (BM, 1, K)
    Dt: torch.Tensor,      # (K, K)
    *,
    n_steps: int,
    tau_start: float = 1.0,
    tau_end: float = 0.06,
    lam_start: float = 2.5,
    lam_end: float = 24.5,
    noise_scale: float = 0.22,
    normalize_scales: bool = False,
    balance_underflow: float = 0.0,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Shared RMS-normalized heavy-ball momentum + weight-decay IRED physics unroll
    using batched `bmm`/`matmul` kernels. Differentiates a smooth L2 capacity barrier
    (`0.5 * sum_c ReLU(load_c - cap_c)^2`, weighted by `2.5` in `g_hard`).
    Returns `(z_final, P_mid, P_final)`.
    """
    z = z_init
    vel = torch.zeros_like(z)
    P_mid: torch.Tensor | None = None
    steps = int(n_steps)
    denom = max(1, steps - 1)
    underflow_w = float(balance_underflow)

    if normalize_scales:
        w_scale = wt.abs().mean(dim=(-2, -1), keepdim=True).clamp_min(1e-6)
        wt_s = wt / w_scale
        capt_s = capt / w_scale
        BM_sz, N_sz, K_sz = z_init.shape
        P_u = torch.full((BM_sz, N_sz, K_sz), 1.0 / float(K_sz), dtype=z_init.dtype, device=z_init.device)
        g_soft_u = Ut + torch.bmm(Ac, torch.matmul(P_u, Dt))
        soft_rms = g_soft_u.pow(2).mean(dim=(-2, -1), keepdim=True).sqrt()
        soft_scale = torch.where(soft_rms > 1e-6, soft_rms / 2.0, torch.ones_like(soft_rms))
        Ut_s = Ut / soft_scale
        Ac_s = Ac / soft_scale
    else:
        wt_s = wt
        capt_s = capt
        Ut_s = Ut
        Ac_s = Ac

    for t in range(steps):
        frac = t / denom
        tau = float(tau_start) * ((float(tau_end) / float(tau_start)) ** frac)
        lam = float(lam_start) + (float(lam_end) - float(lam_start)) * (frac**1.3)
        sig = float(noise_scale) * (1.0 - frac)

        P = F.softmax(z / tau, dim=-1)
        if t == steps // 2:
            P_mid = P

        load = (wt_s * P).sum(dim=1, keepdim=True)
        if underflow_w > 0.0:
            g_cap = wt_s * (F.relu(load - capt_s) - underflow_w * F.relu(capt_s - load))
        else:
            g_cap = wt_s * F.relu(load - capt_s)
        g_hard = torch.bmm(Ah, P) + Mf + 2.5 * g_cap
        g_soft = Ut_s + torch.bmm(Ac_s, torch.matmul(P, Dt))
        grad_phys = lam * g_hard + g_soft
        g_norm = grad_phys / (grad_phys.pow(2).mean(dim=(-2, -1), keepdim=True).sqrt() + 1e-4)

        vel = 0.72 * vel + g_norm
        z = 0.90 * z - 0.40 * vel
        if sig > 1e-4:
            if generator is not None:
                eps = torch.randn(z.shape, dtype=z.dtype, device=z.device, generator=generator)
            else:
                eps = torch.randn_like(z)
            z = z + sig * eps

    P_final = F.softmax(z / float(tau_end), dim=-1)
    return z, (P_mid if P_mid is not None else P_final), P_final


class NeuralEnergyCSPPlanner(nn.Module):
    """
    Brick B: Size-Invariant, Node-Permutation-Equivariant Amortized GNN-JEPA + Heavy-Ball IRED-EBM (`~340K` params).

    Architecture (Via Negativa over chaotic 24-step BPTT):
      1. **Equivariant Global Basin Proposal (`init_net`-only GNN):** 4-layer size-invariant
         coupled `(Node, Slot)` GNN over `(A_hard, A_comm, M_forb, U, weights)` trained via
         **100% label-free Self-Play Expert Iteration** (distilling self-discovered Physics-IRED-45
         basins strictly on small graphs `N in {10, 12, 14}` — ZERO human labels, ZERO BPTT
         explosion!). There is no learned `step_net`; `d_step` is a deprecated no-op kwarg.
      2. **Split-Portfolio RMS Heavy-Ball Free-Energy Annealing (`solve`):** initializes `M/2`
         parallel GPU chains around the learned GNN global basin (`z_gnn + eps`) and `M/2`
         chains from pure random noise (`eps`), then relaxes all `M` chains with heavy-ball
         momentum + weight decay under the Potts + L2 bin-packing barrier + quadratic
         communication Hamiltonian!
    """

    def __init__(
        self,
        *,
        d_hid: int = 96,
        n_init_layers: int = 4,
        d_step: int = 64,  # Deprecated no-op kept for backwards compatibility (`init_net`-only GNN)
        init_scale: float = 0.55,
    ):
        super().__init__()
        self.d_hid = int(d_hid)
        self.d_step = int(d_step)
        self.init_scale = float(init_scale)

        # Init GNN input per (node, slot): [U, M_forb, w/3, deg_h/8, deg_c/8, u_rel, eps_1, eps_2] = 8
        self.init_in = nn.Linear(8, d_hid)
        self.init_layers = nn.ModuleList([_EquivariantCSPLayer(d_hid) for _ in range(int(n_init_layers))])
        self.init_out = nn.Linear(d_hid, 1)
        nn.init.normal_(self.init_out.weight, std=0.02)
        nn.init.zeros_(self.init_out.bias)

    @staticmethod
    def _norm_adj(A: torch.Tensor) -> torch.Tensor:
        deg = A.sum(dim=-1, keepdim=True).clamp(min=1.0)
        return A / deg

    def predict_basin_logits(
        self,
        A_hard: torch.Tensor,          # (B, N, N)
        A_aff: torch.Tensor,           # (B, N, N)
        M_forb: torch.Tensor,          # (B, N, K)
        U: torch.Tensor,               # (B, N, K)
        *,
        weights: torch.Tensor | None = None,  # (B, N)
        noise_std: float = 0.0,
    ) -> torch.Tensor:
        """1-pass size-invariant GNN global basin proposal `(B, N, K)` (`+1.5 ms` on GPU)."""
        B, N, K = U.shape
        dev = U.device
        wt = weights if weights is not None else torch.ones((B, N), dtype=U.dtype, device=dev)
        Ah_n = self._norm_adj(A_hard)
        Ac_n = self._norm_adj(A_aff)
        deg_h = A_hard.sum(dim=-1, keepdim=True).expand(B, N, K) / 8.0
        deg_c = A_aff.sum(dim=-1, keepdim=True).expand(B, N, K) / 8.0
        w_feat = wt.unsqueeze(-1).expand(B, N, K) / 3.0
        u_rel = U - U.mean(dim=-1, keepdim=True)
        if noise_std > 0.0:
            e1 = torch.randn((B, N, K), device=dev) * float(noise_std)
            e2 = torch.randn((B, N, K), device=dev) * float(noise_std)
        else:
            e1 = torch.zeros((B, N, K), device=dev)
            e2 = torch.zeros((B, N, K), device=dev)
        x0 = torch.stack([U, M_forb, w_feat, deg_h, deg_c, u_rel, e1, e2], dim=-1)
        h = F.gelu(self.init_in(x0))
        for layer in self.init_layers:
            h = layer(h, Ah_n, Ac_n)
        return self.init_out(h).squeeze(-1)

    def forward_unroll(
        self,
        A_hard: torch.Tensor,  # (B, N, N)
        A_aff: torch.Tensor,   # (B, N, N)
        M_forb: torch.Tensor,  # (B, N, K)
        U: torch.Tensor,       # (B, N, K)
        *,
        weights: torch.Tensor | None = None,
        cap: torch.Tensor | None = None,
        D_rack: torch.Tensor | None = None,
        n_replicas: int = 16,
        n_steps: int = 24,
        tau_start: float = 1.0,
        tau_end: float = 0.06,
        lam_start: float = 2.5,
        lam_end: float = 24.5,
        noise_scale: float = 0.22,
        use_init_net: bool = True,
        warm_fraction: float = 0.5,
        seed: int | None = None,
    ) -> dict[str, torch.Tensor]:
        """Batched Split-Portfolio Amortized-GNN + RMS Heavy-Ball IRED unroll across `B` graphs x `M` replicas."""
        B, N, K = U.shape
        M = int(n_replicas)
        BM = B * M
        dev = U.device

        wt_b = weights if weights is not None else torch.ones((B, N), dtype=U.dtype, device=dev)
        cap_b = cap if cap is not None else torch.full((B, K), float(N) + 1.0, dtype=U.dtype, device=dev)
        Dt = (D_rack.to(dev) if D_rack is not None else (1.0 - torch.eye(K, dtype=U.dtype, device=dev)))

        gen = torch.Generator(device=dev).manual_seed(int(seed)) if seed is not None else None
        if gen is not None:
            z = torch.randn((B, M, N, K), dtype=U.dtype, device=dev, generator=gen) * 0.25
        else:
            z = torch.randn((B, M, N, K), device=dev) * 0.25
        if use_init_net:
            z_gnn = self.predict_basin_logits(A_hard, A_aff, M_forb, U, weights=wt_b, noise_std=0.0)  # (B, N, K)
            z_std = z_gnn.std(dim=(-2, -1), keepdim=True)
            z_gnn = torch.where(
                (z_std < 1e-6) | torch.isnan(z_std),
                torch.zeros_like(z_gnn),
                z_gnn / (z_std + 1e-4) * self.init_scale,
            )
            m_warm = max(1, int(round(M * float(warm_fraction))))
            z = torch.cat([z[:, :m_warm] + z_gnn.unsqueeze(1), z[:, m_warm:]], dim=1)
        z = z.reshape(BM, N, K)

        Ah = A_hard.unsqueeze(1).expand(B, M, N, N).reshape(BM, N, N)
        Ac = A_aff.unsqueeze(1).expand(B, M, N, N).reshape(BM, N, N)
        Mf = M_forb.unsqueeze(1).expand(B, M, N, K).reshape(BM, N, K)
        Ut = U.unsqueeze(1).expand(B, M, N, K).reshape(BM, N, K)
        wt = wt_b.unsqueeze(1).expand(B, M, N).reshape(BM, N, 1)
        capt = cap_b.unsqueeze(1).expand(B, M, K).reshape(BM, 1, K)

        z_final, P_mid, P_final = _physics_ired_unroll(
            z,
            Ah,
            Ac,
            Mf,
            Ut,
            wt,
            capt,
            Dt,
            n_steps=n_steps,
            tau_start=tau_start,
            tau_end=tau_end,
            lam_start=lam_start,
            lam_end=lam_end,
            noise_scale=noise_scale,
            generator=gen,
        )
        return {
            "P_final": P_final.view(B, M, N, K),
            "P_mid": P_mid.view(B, M, N, K),
            "z_final": z_final.view(B, M, N, K),
        }

    @torch.no_grad()
    def solve(
        self,
        inst: WeightedCSPInstance,
        *,
        n_replicas: int = 64,
        n_steps: int = 45,
        polish_passes: int = 0,
        use_init_net: bool = True,
        warm_fraction: float = 0.5,
        seed: int | None = None,
        method_name: str = "neural_amortized_ired_ebm",
    ) -> CSPSolution:
        """
        Solve a single `WeightedCSPInstance` across `n_replicas` parallel GPU chains
        (Split-Portfolio Amortized GNN + RMS Heavy-Ball IRED), verifying every replica
        against the EXACT discrete physical Hamiltonian (L1 capacity overflow).
        """
        dev = next(self.parameters()).device
        Ah, Ac, Mf, Ut, wt, capt, Dt = inst.effective_tensors(dev)
        if dev.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()

        out = self.forward_unroll(
            Ah.unsqueeze(0),
            Ac.unsqueeze(0),
            Mf.unsqueeze(0),
            Ut.unsqueeze(0),
            weights=wt.unsqueeze(0),
            cap=capt.unsqueeze(0),
            D_rack=Dt,
            n_replicas=n_replicas,
            n_steps=n_steps,
            use_init_net=use_init_net,
            warm_fraction=warm_fraction,
            seed=seed,
        )
        c_all = out["z_final"].squeeze(0).argmax(dim=-1)
        c_best, hv_best, sc_best = _select_and_polish_replicas(
            c_all, Ah, Ac, Mf, Ut, wt, capt, Dt, polish_passes=polish_passes
        )
        if dev.type == "cuda":
            torch.cuda.synchronize()
        dt_ms = (time.perf_counter() - t0) * 1000.0
        return CSPSolution(
            assignment=c_best,
            hard_violations=hv_best,
            soft_cost=sc_best,
            feasible=(hv_best <= 1e-4),
            latency_ms=dt_ms,
            method=method_name,
        )


def _pick_best_replica_idx(hv: torch.Tensor, sc: torch.Tensor) -> int:
    """Exact lexicographic replica selection: feasible > infeasible, min hv, then min sc."""
    feas = hv <= 1e-4
    if bool(feas.any().item()):
        sc_masked = sc.masked_fill(~feas, float("inf"))
        return int(sc_masked.argmin().item())
    min_hv = hv.min()
    near_best = hv <= min_hv + 1e-5
    sc_masked = sc.masked_fill(~near_best, float("inf"))
    return int(sc_masked.argmin().item())


def _rank_replicas_top_k(hv: torch.Tensor, sc: torch.Tensor, k: int) -> torch.Tensor:
    """Ranks replicas lexicographically by `(feasible desc, hv asc, sc asc)` without overflow."""
    feas_vals = torch.where(hv <= 1e-4, torch.zeros_like(hv), torch.ones_like(hv))
    sc_span = (sc.max() - sc.min()).clamp_min(1.0)
    sc_norm = (sc - sc.min()) / sc_span
    # Normalize hv within infeasible replicas while strictly preserving feasibility priority
    hv_span = hv.max().clamp_min(1.0)
    hv_norm = hv / hv_span
    key = feas_vals * 100.0 + hv_norm * 10.0 + sc_norm
    return torch.topk(key, k=min(int(k), hv.numel()), largest=False).indices


def _select_lexicographic_move(
    d_hard: torch.Tensor,  # (R, C)
    d_soft: torch.Tensor,  # (R, C)
    valid_mask: torch.Tensor,  # (R, C) bool
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Exact scale-free lexicographic move selector per replica:
      - Prefers strictly hard-violation-reducing moves (`d_hard < -1e-4`), breaking ties by `d_soft`.
      - Otherwise picks the best soft-cost-improving move with `d_hard <= 1e-4` and `d_soft < -1e-4`.
    Returns `(improve: (R,) bool, best_idx: (R,) long)`.
    """
    inf = torch.tensor(float("inf"), dtype=d_hard.dtype, device=d_hard.device)
    # 1. Hard-improving moves (rank strictly by d_hard, tie-break by normalized d_soft)
    h_imp_mask = valid_mask & (d_hard < -1e-4)
    dh_min_val, dh_min_idx = d_hard.masked_fill(~h_imp_mask, inf).min(dim=-1)
    has_h_imp = torch.isfinite(dh_min_val)
    # Break near-ties in d_hard using d_soft
    h_tie_mask = h_imp_mask & (d_hard <= dh_min_val.unsqueeze(-1) + 1e-5)
    _, h_best_idx = d_soft.masked_fill(~h_tie_mask, inf).min(dim=-1)
    h_best_idx = torch.where(has_h_imp, h_best_idx, dh_min_idx)

    # 2. Neutral-hard, strictly soft-improving moves
    s_imp_mask = valid_mask & (d_hard <= 1e-4) & (d_soft < -1e-4)
    ds_min_val, s_best_idx = d_soft.masked_fill(~s_imp_mask, inf).min(dim=-1)
    has_s_imp = torch.isfinite(ds_min_val)

    improve = has_h_imp | has_s_imp
    best_idx = torch.where(has_h_imp, h_best_idx, s_best_idx)
    best_idx = torch.where(improve, best_idx, torch.zeros_like(best_idx))
    return improve, best_idx


@torch.no_grad()
def _vectorized_polish_replicas(
    c_all: torch.Tensor,   # (M, N) long on device
    Ah: torch.Tensor,      # (N, N)
    Ac: torch.Tensor,      # (N, N)
    Mf: torch.Tensor,      # (N, K)
    Ut: torch.Tensor,      # (N, K)
    wt: torch.Tensor,      # (N,) or (N, K)
    capt: torch.Tensor,    # (K,)
    Dt: torch.Tensor,      # (K, K)
    *,
    n_1opt_rounds: int = 10,
    n_2swap_rounds: int = 5,
    top_r_2swap: int = 32,
    max_2swap_pairs: int = 16384,
) -> tuple[list[int], float, float]:
    """
    Fast sync-free vectorized GPU polish combining:
      1. Steepest-descent 1-opt (`O(1)` launches/round across all `M x N x K` moves).
      2. Exact all-pairs 2-swap on the top-`R` replicas (breaks 2-swap bin-packing walls and QAP local optima).
    Supports both 1D `(N,)` and 2D `(N, K)` slot-dependent weights with exact lexicographic
    feasibility-first selection regardless of objective scale.
    """
    M, N = c_all.shape
    K = Ut.shape[1]
    dev = c_all.device
    c = c_all.clone()
    w_mat = _weights_to_nk(wt.to(device=dev, dtype=torch.float32), N, K)  # (N, K)

    P_oh = F.one_hot(c, num_classes=K).float()        # (M, N, K)
    loads = (w_mat.unsqueeze(0) * P_oh).sum(dim=1)    # (M, K)
    AhP = torch.matmul(Ah, P_oh)                      # (M, N, K)
    AcPDt = torch.matmul(Ac, torch.matmul(P_oh, Dt))  # (M, N, K)

    # Zero-diag safety for incremental delta formulas
    Ah_diag = torch.diagonal(Ah)
    Ac_diag = torch.diagonal(Ac)
    Dt_diag = torch.diagonal(Dt)
    has_diag = bool((Ah_diag.abs().max() > 1e-8) or (Ac_diag.abs().max() > 1e-8))
    if has_diag:
        AhP_off = AhP - Ah_diag.view(1, N, 1) * P_oh
        AcPDt_off = AcPDt - Ac_diag.view(1, N, 1) * torch.matmul(P_oh, Dt)
    else:
        AhP_off = AhP
        AcPDt_off = AcPDt

    # Phase 1: Vectorized steepest-descent 1-opt
    if n_1opt_rounds > 0 and K >= 2:
        ar_m = torch.arange(M, device=dev)
        capt_row = capt.view(1, 1, K)
        w_exp = w_mat.unsqueeze(0)  # (1, N, K)
        for rnd in range(int(n_1opt_rounds)):
            w_old = w_exp.expand(M, N, K).gather(2, c.unsqueeze(-1))          # (M, N, 1)
            l_old = loads.gather(1, c).unsqueeze(-1)                          # (M, N, 1)
            cap_old = capt[c].unsqueeze(-1)                                   # (M, N, 1)
            rem_delta = F.relu(l_old - w_old - cap_old - 1e-5) - F.relu(l_old - cap_old - 1e-5)
            cur_load = loads.unsqueeze(1)                                     # (M, 1, K)
            add_delta = F.relu(cur_load + w_exp - capt_row - 1e-5) - F.relu(cur_load - capt_row - 1e-5)
            d_cap = add_delta + rem_delta                                     # (M, N, K)

            h_all = AhP_off + Mf.unsqueeze(0)
            if has_diag:
                h_all = h_all + 0.5 * Ah_diag.view(1, N, 1)
            d_hard = (h_all - h_all.gather(2, c.unsqueeze(-1))) + d_cap

            s_all = Ut.unsqueeze(0) + AcPDt_off
            if has_diag:
                s_all = s_all + 0.5 * Ac_diag.view(1, N, 1) * Dt_diag.view(1, 1, K)
            d_soft = s_all - s_all.gather(2, c.unsqueeze(-1))

            valid = (P_oh < 0.5).view(M, N * K)
            improve, best_idx = _select_lexicographic_move(d_hard.view(M, N * K), d_soft.view(M, N * K), valid)
            if (rnd + 1) % 4 == 0 and not bool(improve.any().item()):
                break

            bu = best_idx // K
            bk = best_idx % K
            old_k = c[ar_m, bu]
            new_k = torch.where(improve, bk, old_k)
            c[ar_m, bu] = new_k

            old_oh = F.one_hot(old_k, num_classes=K).float()
            new_oh = F.one_hot(new_k, num_classes=K).float()
            delta_oh = new_oh - old_oh
            P_oh[ar_m, bu, :] = new_oh
            loads = loads - w_mat[bu, old_k].unsqueeze(-1) * old_oh + w_mat[bu, new_k].unsqueeze(-1) * new_oh
            if has_diag:
                AhP_off = torch.matmul(Ah, P_oh) - Ah_diag.view(1, N, 1) * P_oh
                AcPDt_off = torch.matmul(Ac, torch.matmul(P_oh, Dt)) - Ac_diag.view(1, N, 1) * torch.matmul(P_oh, Dt)
            else:
                AhP_off = AhP_off + Ah[bu].unsqueeze(-1) * delta_oh.unsqueeze(1)
                AcPDt_off = AcPDt_off + Ac[bu].unsqueeze(-1) * torch.matmul(delta_oh, Dt).unsqueeze(1)

    # Phase 2: Exact all-pairs 2-swap on top-R replicas
    if n_2swap_rounds > 0 and N >= 2 and K >= 2:
        hv0, sc0 = evaluate_csp_batch_probs(P_oh, Ah, Ac, Mf, Ut, w_mat, capt, Dt)
        top_idx = _rank_replicas_top_k(hv0, sc0, top_r_2swap)
        c = c[top_idx]
        P_oh = P_oh[top_idx]
        loads = loads[top_idx]
        AhP_off = AhP_off[top_idx]
        AcPDt_off = AcPDt_off[top_idx]
        R = c.shape[0]

        tri_u, tri_v = torch.triu_indices(N, N, offset=1, device=dev)
        if tri_u.numel() > int(max_2swap_pairs):
            g_sub = torch.Generator(device=dev).manual_seed(1337)
            sel = torch.randperm(tri_u.numel(), generator=g_sub, device=dev)[: int(max_2swap_pairs)]
            tri_u = tri_u[sel]
            tri_v = tri_v[sel]
        Ah_uv = Ah[tri_u, tri_v]
        Ac_uv = Ac[tri_u, tri_v]
        ar_r = torch.arange(R, device=dev)
        ar_r1 = ar_r.unsqueeze(1)

        for _ in range(int(n_2swap_rounds)):
            cu = c[:, tri_u]
            cv = c[:, tri_v]
            valid = cu != cv

            d_forb = (Mf[tri_u, cv] - Mf[tri_u, cu]) + (Mf[tri_v, cu] - Mf[tri_v, cv])
            d_edge = (
                (AhP_off[ar_r1, tri_u, cv] - AhP_off[ar_r1, tri_u, cu])
                + (AhP_off[ar_r1, tri_v, cu] - AhP_off[ar_r1, tri_v, cv])
                - 2.0 * Ah_uv
            )
            if has_diag:
                d_edge = d_edge + 0.5 * (
                    Ah_diag[tri_u] * (0.0) + Ah_diag[tri_v] * (0.0)
                )  # diag term c_u->c_v stays P_{u,c_u}^2=1!

            l_cu = loads[ar_r1, cu]
            l_cv = loads[ar_r1, cv]
            cap_cu = capt[cu]
            cap_cv = capt[cv]
            d_l_cu = w_mat[tri_v, cu] - w_mat[tri_u, cu]
            d_l_cv = w_mat[tri_u, cv] - w_mat[tri_v, cv]
            d_cap = (
                (F.relu(l_cu + d_l_cu - cap_cu - 1e-5) - F.relu(l_cu - cap_cu - 1e-5))
                + (F.relu(l_cv + d_l_cv - cap_cv - 1e-5) - F.relu(l_cv - cap_cv - 1e-5))
            )
            d_hard = d_forb + d_edge + d_cap

            d_u = (Ut[tri_u, cv] - Ut[tri_u, cu]) + (Ut[tri_v, cu] - Ut[tri_v, cv])
            d_comm = (
                (AcPDt_off[ar_r1, tri_u, cv] - AcPDt_off[ar_r1, tri_u, cu])
                + (AcPDt_off[ar_r1, tri_v, cu] - AcPDt_off[ar_r1, tri_v, cv])
                + Ac_uv * (2.0 * Dt[cu, cv] - Dt_diag[cu] - Dt_diag[cv])
            )
            if has_diag:
                d_comm = d_comm + 0.5 * (
                    Ac_diag[tri_u] * (Dt_diag[cv] - Dt_diag[cu])
                    + Ac_diag[tri_v] * (Dt_diag[cu] - Dt_diag[cv])
                )
            d_soft = d_u + d_comm

            improve, best_p = _select_lexicographic_move(d_hard, d_soft, valid)
            if not bool(improve.any().item()):
                break

            bu = tri_u[best_p]
            bv = tri_v[best_p]
            old_cu = c[ar_r, bu]
            old_cv = c[ar_r, bv]
            new_cu = torch.where(improve, old_cv, old_cu)
            new_cv = torch.where(improve, old_cu, old_cv)
            c[ar_r, bu] = new_cu
            c[ar_r, bv] = new_cv

            old_u_oh = F.one_hot(old_cu, num_classes=K).float()
            new_u_oh = F.one_hot(new_cu, num_classes=K).float()
            old_v_oh = F.one_hot(old_cv, num_classes=K).float()
            new_v_oh = F.one_hot(new_cv, num_classes=K).float()
            du_oh = new_u_oh - old_u_oh
            dv_oh = new_v_oh - old_v_oh
            P_oh[ar_r, bu, :] = new_u_oh
            P_oh[ar_r, bv, :] = new_v_oh
            loads = (
                loads
                - w_mat[bu, old_cu].unsqueeze(-1) * old_u_oh
                + w_mat[bu, new_cu].unsqueeze(-1) * new_u_oh
                - w_mat[bv, old_cv].unsqueeze(-1) * old_v_oh
                + w_mat[bv, new_cv].unsqueeze(-1) * new_v_oh
            )
            if has_diag:
                AhP_off = torch.matmul(Ah, P_oh) - Ah_diag.view(1, N, 1) * P_oh
                AcPDt_off = torch.matmul(Ac, torch.matmul(P_oh, Dt)) - Ac_diag.view(1, N, 1) * torch.matmul(P_oh, Dt)
            else:
                AhP_off = (
                    AhP_off
                    + Ah[bu].unsqueeze(-1) * du_oh.unsqueeze(1)
                    + Ah[bv].unsqueeze(-1) * dv_oh.unsqueeze(1)
                )
                AcPDt_off = (
                    AcPDt_off
                    + Ac[bu].unsqueeze(-1) * torch.matmul(du_oh, Dt).unsqueeze(1)
                    + Ac[bv].unsqueeze(-1) * torch.matmul(dv_oh, Dt).unsqueeze(1)
                )

    hv, sc = evaluate_csp_batch_probs(P_oh, Ah, Ac, Mf, Ut, w_mat, capt, Dt)
    best_m = _pick_best_replica_idx(hv, sc)
    return [int(x) for x in c[best_m].tolist()], float(hv[best_m].item()), float(sc[best_m].item())


@torch.no_grad()
def _select_and_polish_replicas(
    c_all: torch.Tensor,   # (M, N) long on device
    Ah: torch.Tensor,      # (N, N)
    Ac: torch.Tensor,      # (N, N)
    Mf: torch.Tensor,      # (N, K)
    Ut: torch.Tensor,      # (N, K)
    wt: torch.Tensor,      # (N,) or (N, K)
    capt: torch.Tensor,    # (K,)
    Dt: torch.Tensor,      # (K, K)
    *,
    polish_passes: int = 0,
    polish_1opt_rounds: int = 0,
    polish_2swap_rounds: int = 0,
    polish_top_r: int = 32,
) -> tuple[list[int], float, float]:
    """Exact discrete physical scoring + optional fast vectorized GPU 1-opt & 2-swap polish."""
    r1 = int(polish_1opt_rounds)
    r2 = int(polish_2swap_rounds)
    if polish_passes > 0 and r1 == 0 and r2 == 0:
        r1 = 6 * int(polish_passes)
        r2 = 3 * int(polish_passes)
    if r1 > 0 or r2 > 0:
        return _vectorized_polish_replicas(
            c_all,
            Ah,
            Ac,
            Mf,
            Ut,
            wt,
            capt,
            Dt,
            n_1opt_rounds=r1,
            n_2swap_rounds=r2,
            top_r_2swap=int(polish_top_r),
        )

    K = Ut.shape[1]
    P_oh = F.one_hot(c_all, num_classes=K).float()
    hv, sc = evaluate_csp_batch_probs(P_oh, Ah, Ac, Mf, Ut, wt, capt, Dt)
    best_m = _pick_best_replica_idx(hv, sc)
    return [int(x) for x in c_all[best_m].tolist()], float(hv[best_m].item()), float(sc[best_m].item())


# ----------------------------------------------------------------------
# Brick B v2: Capacity- & Topology-Aware Neural-Guided IRED-EBM (~0.41M)
# ----------------------------------------------------------------------
class _TopologyAwareCSPLayer(nn.Module):
    """
    Size- and slot-count-invariant message-passing layer over `(Node, Slot)` incorporating:
      - Hard-conflict neighbor messages (`A_hard_norm @ h`)
      - Same-slot communication messages (`A_comm_norm @ h`)
      - Rack-proximity communication messages (`A_comm_norm @ (D_prox_norm @ h)`)
      - Cross-slot context pooling (`mean` and `max` over `K` slots of each node)
    """

    def __init__(self, d_hid: int):
        super().__init__()
        self.d_hid = int(d_hid)
        self.lin = nn.Linear(6 * d_hid, d_hid)
        self.norm = nn.LayerNorm(d_hid)
        self.ff = nn.Sequential(
            nn.Linear(d_hid, 2 * d_hid),
            nn.GELU(),
            nn.Linear(2 * d_hid, d_hid),
        )
        self.norm2 = nn.LayerNorm(d_hid)

    def forward(
        self,
        h: torch.Tensor,           # (BM, N, K, D)
        A_hard_norm: torch.Tensor, # (BM, N, N)
        A_comm_norm: torch.Tensor, # (BM, N, N)
        D_prox_norm: torch.Tensor, # (K, K)
    ) -> torch.Tensor:
        BM, N, K, D = h.shape
        h_flat = h.reshape(BM, N, K * D)
        m_hard = torch.bmm(A_hard_norm, h_flat).reshape(BM, N, K, D)
        m_comm_same = torch.bmm(A_comm_norm, h_flat).reshape(BM, N, K, D)
        h_prox = torch.matmul(D_prox_norm, h.reshape(BM * N, K, D)).reshape(BM, N, K, D)
        m_comm_prox = torch.bmm(A_comm_norm, h_prox.reshape(BM, N, K * D)).reshape(BM, N, K, D)
        s_mean = h.mean(dim=2, keepdim=True).expand(-1, -1, K, -1)
        s_max = h.max(dim=2, keepdim=True).values.expand(-1, -1, K, -1)

        cat = torch.cat([h, m_hard, m_comm_same, m_comm_prox, s_mean, s_max], dim=-1)
        h = self.norm(h + F.gelu(self.lin(cat)))
        h = self.norm2(h + self.ff(h))
        return h


class NeuralEnergyCSPPlannerV2(nn.Module):
    """
    Brick B v2: Capacity- & `D_rack`-Topology-Aware Amortized GNN + RMS Heavy-Ball IRED-EBM.

    Upgrades over v1 (`NeuralEnergyCSPPlanner`):
      - Dimensionless scale-invariant node-slot features observing `cap`, 1D/2D `weights`,
        global load ratio, relative slot capacity, degree ratios, and `D_rack` centrality.
      - Topology-aware slot-proximity message passing over `D_rack` (`_TopologyAwareCSPLayer`).
      - Arbitrary `K` (number of slots) and arbitrary `N` (zero-shot size transfer).
      - Native dimensionless scale normalization in `_physics_ired_unroll` + sync-free
        vectorized GPU 1-opt & all-pairs 2-swap polish.
    """

    def __init__(
        self,
        *,
        d_hid: int = 96,
        n_init_layers: int = 4,
        init_scale: float = 0.55,
    ):
        super().__init__()
        self.d_hid = int(d_hid)
        self.init_scale = float(init_scale)
        # 11 dimensionless features per (node, slot):
        # [u_z, u_sc, M_forb, w_over_cap, global_load_ratio, slot_cap_rel,
        #  deg_h_k, deg_c_rel, d_rack_mean, eps_1, eps_2]
        self.init_in = nn.Linear(11, d_hid)
        self.init_layers = nn.ModuleList([_TopologyAwareCSPLayer(d_hid) for _ in range(int(n_init_layers))])
        self.init_out = nn.Linear(d_hid, 1)
        nn.init.normal_(self.init_out.weight, std=0.02)
        nn.init.zeros_(self.init_out.bias)

    @staticmethod
    def _norm_adj(A: torch.Tensor) -> torch.Tensor:
        deg = A.sum(dim=-1, keepdim=True).clamp(min=1.0)
        return A / deg

    def predict_basin_logits(
        self,
        A_hard: torch.Tensor,          # (B, N, N)
        A_aff: torch.Tensor,           # (B, N, N)
        M_forb: torch.Tensor,          # (B, N, K)
        U: torch.Tensor,               # (B, N, K)
        *,
        weights: torch.Tensor | None = None,  # (B, N) or (B, N, K)
        cap: torch.Tensor | None = None,      # (B, K)
        D_rack: torch.Tensor | None = None,   # (K, K)
        noise_std: float = 0.0,
    ) -> torch.Tensor:
        """1-pass capacity- & topology-aware GNN global basin proposal `(B, N, K)`."""
        B, N, K = U.shape
        dev = U.device
        dtype = U.dtype
        w_mat = _weights_to_bnk(weights, B, N, K, dtype=dtype, device=dev)
        if cap is not None:
            cap_safe = cap.to(device=dev, dtype=dtype).clamp_min(1e-6)
        else:
            cap_safe = (w_mat.max(dim=-1).values.sum(dim=-1, keepdim=True) + 1.0).expand(B, K)
        Dt = D_rack.to(device=dev, dtype=dtype) if D_rack is not None else (1.0 - torch.eye(K, dtype=dtype, device=dev))
        Dt_norm = Dt / Dt.max().clamp_min(1e-6)
        S_prox = (1.0 - Dt_norm).clamp_min(0.0)
        D_prox_norm = S_prox / S_prox.sum(dim=-1, keepdim=True).clamp_min(1e-6)

        u_z = (U - U.mean(dim=-1, keepdim=True)) / (U.std(dim=-1, keepdim=True, unbiased=False).clamp_min(1e-4) + 0.1)
        u_sc = U / (U.abs().mean(dim=(-2, -1), keepdim=True) + 0.1)
        w_over_cap = (w_mat / cap_safe.unsqueeze(1)).clamp(0.0, 5.0)
        global_load_ratio = (
            (w_mat.mean(dim=-1).sum(dim=-1, keepdim=True) / cap_safe.sum(dim=-1, keepdim=True).clamp_min(1e-6))
            .clamp(0.0, 3.0)
            .unsqueeze(-1)
            .expand(B, N, K)
        )
        slot_cap_rel = (cap_safe / cap_safe.mean(dim=-1, keepdim=True).clamp_min(1e-6)).clamp(0.0, 4.0).unsqueeze(1).expand(B, N, K)
        deg_h_k = (A_hard.sum(dim=-1, keepdim=True) / max(1.0, float(K))).expand(B, N, K)
        deg_c_raw = A_aff.sum(dim=-1, keepdim=True)
        deg_c_rel = (deg_c_raw / (deg_c_raw.mean(dim=1, keepdim=True) + 0.1)).expand(B, N, K)
        d_rack_mean = Dt_norm.mean(dim=-1).view(1, 1, K).expand(B, N, K)

        if noise_std > 0.0:
            e1 = torch.randn((B, N, K), dtype=dtype, device=dev) * float(noise_std)
            e2 = torch.randn((B, N, K), dtype=dtype, device=dev) * float(noise_std)
        else:
            e1 = torch.zeros((B, N, K), dtype=dtype, device=dev)
            e2 = torch.zeros((B, N, K), dtype=dtype, device=dev)

        x0 = torch.stack(
            [u_z, u_sc, M_forb, w_over_cap, global_load_ratio, slot_cap_rel, deg_h_k, deg_c_rel, d_rack_mean, e1, e2],
            dim=-1,
        )
        Ah_n = self._norm_adj(A_hard)
        Ac_n = self._norm_adj(A_aff)
        h = F.gelu(self.init_in(x0))
        for layer in self.init_layers:
            h = layer(h, Ah_n, Ac_n, D_prox_norm)
        return self.init_out(h).squeeze(-1)

    def forward_unroll(
        self,
        A_hard: torch.Tensor,  # (B, N, N)
        A_aff: torch.Tensor,   # (B, N, N)
        M_forb: torch.Tensor,  # (B, N, K)
        U: torch.Tensor,       # (B, N, K)
        *,
        weights: torch.Tensor | None = None,  # (B, N) or (B, N, K)
        cap: torch.Tensor | None = None,      # (B, K)
        D_rack: torch.Tensor | None = None,   # (K, K)
        n_replicas: int = 64,
        n_steps: int = 45,
        tau_start: float = 1.0,
        tau_end: float = 0.06,
        lam_start: float = 2.5,
        lam_end: float = 24.5,
        noise_scale: float = 0.22,
        use_init_net: bool = True,
        warm_fraction: float = 0.5,
        normalize_scales: bool = True,
        balance_underflow: float = 0.0,
        seed: int | None = None,
    ) -> dict[str, torch.Tensor]:
        """Batched Split-Portfolio Topology-Aware GNN + Scale-Normalized Heavy-Ball IRED unroll."""
        B, N, K = U.shape
        M = int(n_replicas)
        BM = B * M
        dev = U.device
        dtype = U.dtype

        w_mat_b = _weights_to_bnk(weights, B, N, K, dtype=dtype, device=dev)
        cap_b = (
            cap.to(device=dev, dtype=dtype)
            if cap is not None
            else (w_mat_b.max(dim=-1).values.sum(dim=-1, keepdim=True) + 1.0).expand(B, K)
        )
        Dt = D_rack.to(device=dev, dtype=dtype) if D_rack is not None else (1.0 - torch.eye(K, dtype=dtype, device=dev))

        gen = torch.Generator(device=dev).manual_seed(int(seed)) if seed is not None else None
        if gen is not None:
            z = torch.randn((B, M, N, K), dtype=dtype, device=dev, generator=gen) * 0.25
        else:
            z = torch.randn((B, M, N, K), dtype=dtype, device=dev) * 0.25
        if use_init_net:
            z_gnn = self.predict_basin_logits(
                A_hard, A_aff, M_forb, U, weights=w_mat_b, cap=cap_b, D_rack=Dt, noise_std=0.0
            )
            z_std = z_gnn.std(dim=(-2, -1), keepdim=True)
            z_gnn = torch.where(
                (z_std < 1e-6) | torch.isnan(z_std),
                torch.zeros_like(z_gnn),
                z_gnn / (z_std + 1e-4) * self.init_scale,
            )
            m_warm = max(1, int(round(M * float(warm_fraction))))
            z = torch.cat([z[:, :m_warm] + z_gnn.unsqueeze(1), z[:, m_warm:]], dim=1)
        z = z.reshape(BM, N, K)

        Ah = A_hard.unsqueeze(1).expand(B, M, N, N).reshape(BM, N, N)
        Ac = A_aff.unsqueeze(1).expand(B, M, N, N).reshape(BM, N, N)
        Mf = M_forb.unsqueeze(1).expand(B, M, N, K).reshape(BM, N, K)
        Ut = U.unsqueeze(1).expand(B, M, N, K).reshape(BM, N, K)
        wt = w_mat_b.unsqueeze(1).expand(B, M, N, K).reshape(BM, N, K)
        capt = cap_b.unsqueeze(1).expand(B, M, K).reshape(BM, 1, K)

        z_final, P_mid, P_final = _physics_ired_unroll(
            z,
            Ah,
            Ac,
            Mf,
            Ut,
            wt,
            capt,
            Dt,
            n_steps=n_steps,
            tau_start=tau_start,
            tau_end=tau_end,
            lam_start=lam_start,
            lam_end=lam_end,
            noise_scale=noise_scale,
            normalize_scales=normalize_scales,
            balance_underflow=balance_underflow,
            generator=gen,
        )
        return {
            "P_final": P_final.view(B, M, N, K),
            "P_mid": P_mid.view(B, M, N, K),
            "z_final": z_final.view(B, M, N, K),
        }

    @torch.no_grad()
    def solve(
        self,
        inst: WeightedCSPInstance,
        *,
        n_replicas: int = 256,
        n_steps: int = 45,
        polish_passes: int = 0,
        polish_1opt_rounds: int = 0,
        polish_2swap_rounds: int = 0,
        polish_top_r: int = 32,
        use_init_net: bool = True,
        warm_fraction: float = 0.5,
        normalize_scales: bool = True,
        balance_underflow: float | None = None,
        seed: int | None = None,
        method_name: str = "neural_v2_ired_ebm",
    ) -> CSPSolution:
        dev = next(self.parameters()).device
        Ah, Ac, Mf, Ut, wt, capt, Dt = inst.effective_tensors(dev)
        N, K = inst.n_nodes, inst.n_slots
        w_mat = _weights_to_nk(wt, N, K)
        uf = _auto_balance_underflow(wt, capt, balance_underflow) if normalize_scales else 0.0

        if dev.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()

        out = self.forward_unroll(
            Ah.unsqueeze(0),
            Ac.unsqueeze(0),
            Mf.unsqueeze(0),
            Ut.unsqueeze(0),
            weights=w_mat.unsqueeze(0),
            cap=capt.unsqueeze(0),
            D_rack=Dt,
            n_replicas=n_replicas,
            n_steps=n_steps,
            use_init_net=use_init_net,
            warm_fraction=warm_fraction,
            normalize_scales=normalize_scales,
            balance_underflow=uf,
            seed=seed,
        )
        c_all = out["z_final"].squeeze(0).argmax(dim=-1)
        c_best, hv_best, sc_best = _select_and_polish_replicas(
            c_all,
            Ah,
            Ac,
            Mf,
            Ut,
            w_mat,
            capt,
            Dt,
            polish_passes=polish_passes,
            polish_1opt_rounds=polish_1opt_rounds,
            polish_2swap_rounds=polish_2swap_rounds,
            polish_top_r=polish_top_r,
        )
        if dev.type == "cuda":
            torch.cuda.synchronize()
        dt_ms = (time.perf_counter() - t0) * 1000.0
        return CSPSolution(
            assignment=c_best,
            hard_violations=hv_best,
            soft_cost=sc_best,
            feasible=(hv_best <= 1e-4),
            latency_ms=dt_ms,
            method=method_name,
        )


@torch.no_grad()
def solve_csp_physics_ired(
    inst: WeightedCSPInstance,
    *,
    n_replicas: int = 64,
    n_steps: int = 45,
    polish_passes: int = 0,
    polish_1opt_rounds: int = 0,
    polish_2swap_rounds: int = 0,
    polish_top_r: int = 32,
    normalize_scales: bool = False,
    balance_underflow: float | None = None,
    seed: int | None = None,
    device: str | torch.device = "cpu",
) -> CSPSolution:
    """
    Pure Zero-Parameter Physics RMS Heavy-Ball IRED-EBM (`0` learned weights):
    Exact Via Negativa ablation baseline sharing `_physics_ired_unroll` with Brick B v1/v2!
    """
    dev = torch.device(device)
    Ah, Ac, Mf, Ut, wt, capt, Dt = inst.effective_tensors(dev)
    N, K = inst.n_nodes, inst.n_slots
    w_mat = _weights_to_nk(wt, N, K) if wt.ndim == 2 else wt.view(N, 1)
    uf = _auto_balance_underflow(wt, capt, balance_underflow) if normalize_scales else 0.0

    if dev.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    M = int(n_replicas)
    gen = torch.Generator(device=dev).manual_seed(int(seed)) if seed is not None else None
    if gen is not None:
        z_init = torch.randn((M, N, K), dtype=Ut.dtype, device=dev, generator=gen) * 0.25
    else:
        z_init = torch.randn((M, N, K), dtype=Ut.dtype, device=dev) * 0.25

    w_last = w_mat.shape[-1]
    z_final, _, _ = _physics_ired_unroll(
        z_init,
        Ah.unsqueeze(0).expand(M, N, N),
        Ac.unsqueeze(0).expand(M, N, N),
        Mf.unsqueeze(0).expand(M, N, K),
        Ut.unsqueeze(0).expand(M, N, K),
        w_mat.unsqueeze(0).expand(M, N, w_last),
        capt.view(1, 1, K).expand(M, 1, K),
        Dt,
        n_steps=n_steps,
        normalize_scales=normalize_scales,
        balance_underflow=uf,
        generator=gen,
    )

    c_all = z_final.argmax(dim=-1)
    c_best, hv_best, sc_best = _select_and_polish_replicas(
        c_all,
        Ah,
        Ac,
        Mf,
        Ut,
        wt,
        capt,
        Dt,
        polish_passes=polish_passes,
        polish_1opt_rounds=polish_1opt_rounds,
        polish_2swap_rounds=polish_2swap_rounds,
        polish_top_r=polish_top_r,
    )
    if dev.type == "cuda":
        torch.cuda.synchronize()
    dt_ms = (time.perf_counter() - t0) * 1000.0
    return CSPSolution(
        assignment=c_best,
        hard_violations=hv_best,
        soft_cost=sc_best,
        feasible=(hv_best <= 1e-4),
        latency_ms=dt_ms,
        method="pure_physics_ired_0param",
    )


def solve_csp_cpsat_warmstart(
    inst: WeightedCSPInstance,
    *,
    warm_assignment: list[int] | None = None,
    time_limit_s: float = 0.25,
    num_workers: int = 8,
    seed: int = 0,
    scale: int = 10000,
    method_name: str = "cpsat_hybrid",
) -> CSPSolution:
    """
    Hybrid OR-Tools CP-SAT solver with optional `model.add_hint(...)` warm-start from Brick B.
    Uses a lazy import of `ortools` so core `ebt_jepa` remains `torch`-only.
    Supports 1D `(N,)` and 2D `(N, K)` weights, hard conflicts, forbidden slots, linear rack
    distance, `1 - I` Potts distance, and general symmetric `D_rack`.
    """
    from ortools.sat.python import cp_model  # Lazy import (optional `audit` extra)

    t0 = time.perf_counter()
    Ah, Ac, Mf, Ut, wt, capt, Dt = inst.effective_tensors("cpu")
    n, k = inst.n_nodes, inst.n_slots
    w_mat = _weights_to_nk(wt, n, k)

    # Guard against int64 overflow when scaling large floats (e.g., QAP costs)
    max_coeff = max(
        1.0,
        float(Ut.abs().max().item()),
        float((Ac.abs() * Dt.abs().max()).max().item()),
        float(w_mat.abs().max().item()) * float(n),
        float(capt.abs().max().item()),
    )
    eff_scale = int(scale)
    while eff_scale > 1 and max_coeff * eff_scale > 1e12:
        eff_scale //= 10

    Ahl, Acl, Mfl, Ul, wl, capl, Dl = (
        Ah.tolist(),
        Ac.tolist(),
        Mf.tolist(),
        Ut.tolist(),
        w_mat.tolist(),
        capt.tolist(),
        Dt.tolist(),
    )

    model = cp_model.CpModel()
    x: list[list[Any]] = []
    for u in range(n):
        row = []
        for c in range(k):
            v = model.new_bool_var(f"x_{u}_{c}")
            if Mfl[u][c] > 0.5:
                model.add(v == 0)
            row.append(v)
        model.add(sum(row) == 1)
        x.append(row)

    # Hard conflict edges
    for u in range(n):
        for v in range(u + 1, n):
            if Ahl[u][v] > 0.5:
                for c in range(k):
                    model.add(x[u][c] + x[v][c] <= 1)

    # 1D/2D slot capacities (conservative floor on RHS avoids false-feasible float rounding)
    for c in range(k):
        cap_int = int(math.floor(capl[c] * eff_scale + 1e-6))
        terms = [int(round(wl[u][c] * eff_scale)) * x[u][c] for u in range(n)]
        model.add(sum(terms) <= cap_int)

    # Detect D_rack structure for tightest exact linearization
    idx_k = torch.arange(k, dtype=torch.float32)
    linear_D = (idx_k.unsqueeze(0) - idx_k.unsqueeze(1)).abs() / max(1.0, float(k - 1))
    potts_D = 1.0 - torch.eye(k, dtype=torch.float32)
    is_linear = float((Dt - linear_D).abs().max().item()) < 1e-5
    is_potts = float((Dt - potts_D).abs().max().item()) < 1e-5

    obj_terms = []
    for u in range(n):
        for c in range(k):
            coeff = int(round(Ul[u][c] * eff_scale))
            if coeff != 0:
                obj_terms.append(coeff * x[u][c])

    comm_edges = [(u, v, Acl[u][v]) for u in range(n) for v in range(u + 1, n) if Acl[u][v] > 1e-9]
    const_offset = 0
    if comm_edges:
        if is_linear:
            denom = max(1.0, float(k - 1))
            slots = [sum(c * x[u][c] for c in range(k)) for u in range(n)]
            for u, v, a_uv in comm_edges:
                d_uv = model.new_int_var(0, max(0, k - 1), f"d_{u}_{v}")
                model.add(d_uv >= slots[u] - slots[v])
                model.add(d_uv >= slots[v] - slots[u])
                coeff = int(round((a_uv / denom) * eff_scale))
                if coeff != 0:
                    obj_terms.append(coeff * d_uv)
        elif is_potts:
            for u, v, a_uv in comm_edges:
                coeff = int(round(a_uv * eff_scale))
                if coeff == 0:
                    continue
                same_terms = []
                for c in range(k):
                    if Mfl[u][c] > 0.5 or Mfl[v][c] > 0.5:
                        continue
                    s_c = model.new_bool_var(f"s_{u}_{v}_{c}")
                    model.add(s_c <= x[u][c])
                    model.add(s_c <= x[v][c])
                    same_terms.append(s_c)
                const_offset += coeff
                if same_terms:
                    obj_terms.append(-coeff * sum(same_terms))
        else:
            for u, v, a_uv in comm_edges:
                for cu in range(k):
                    if Mfl[u][cu] > 0.5:
                        continue
                    for cv in range(k):
                        if Mfl[v][cv] > 0.5:
                            continue
                        coeff = int(round(a_uv * Dl[cu][cv] * eff_scale))
                        if coeff == 0:
                            continue
                        y = model.new_bool_var(f"y_{u}_{cu}_{v}_{cv}")
                        model.add(y >= x[u][cu] + x[v][cv] - 1)
                        obj_terms.append(coeff * y)

    if obj_terms or const_offset:
        model.minimize(sum(obj_terms) + const_offset)

    # Apply warm-start hints
    warm_hv, warm_sc = float("inf"), float("inf")
    if warm_assignment is not None and len(warm_assignment) == n:
        warm_hv, warm_sc = evaluate_discrete_assignment(inst, warm_assignment)
        for u, c_hint in enumerate(warm_assignment):
            c_h = int(c_hint)
            for c in range(k):
                model.add_hint(x[u][c], 1 if c == c_h else 0)

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = max(0.001, float(time_limit_s))
    solver.parameters.num_search_workers = int(num_workers)
    solver.parameters.random_seed = int(seed)
    status = solver.solve(model)
    status_name = solver.status_name(status)
    dt_ms = (time.perf_counter() - t0) * 1000.0

    if status in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        c_sol = [int(next(c for c in range(k) if solver.value(x[u][c]) == 1)) for u in range(n)]
    else:
        c_sol = [int(z) for z in (inst.U + inst.M_forb * 1e4).argmin(dim=-1).tolist()]

    hv, sc = evaluate_discrete_assignment(inst, c_sol)
    used_warm_fallback = False
    if warm_assignment is not None and len(warm_assignment) == n:
        warm_feas = warm_hv <= 1e-4
        sol_feas = hv <= 1e-4
        if (warm_feas and not sol_feas) or (warm_feas and sol_feas and warm_sc < sc - 1e-5):
            c_sol = [int(z) for z in warm_assignment]
            hv, sc = warm_hv, warm_sc
            used_warm_fallback = True
    return CSPSolution(
        assignment=c_sol,
        hard_violations=hv,
        soft_cost=sc,
        feasible=(hv <= 1e-4),
        latency_ms=dt_ms,
        method=method_name,
        extra={"status": status_name, "used_warm_fallback": used_warm_fallback, "scale": eff_scale},
    )


# ----------------------------------------------------------------------
# Brick V (EditableVSAMemory) -> Brick B (NeuralEnergyCSPPlanner) Bridge
# ----------------------------------------------------------------------
@torch.no_grad()
def derive_forbidden_mask_from_memory(
    memory: Any,
    node_names: list[str],
    slot_forb_predicates: list[str],
) -> torch.Tensor:
    """
    Unified Brick V -> Brick B cognitive bridge:
      Queries `EditableVSAMemory` for each `(node, forbidden_slot_predicate)` pair so
      multi-hop Horn deductions & live belief revisions in VSA memory dynamically update
      the hard barrier mask `M_forb` of `NeuralEnergyCSPPlanner`!
    """
    N = len(node_names)
    K = len(slot_forb_predicates)
    M_forb = torch.zeros((N, K), dtype=torch.float32)
    for u, name in enumerate(node_names):
        for c, pred in enumerate(slot_forb_predicates):
            res = memory.query_str(name, pred, pol=0)
            if res.verdict == "True":
                M_forb[u, c] = 1.0
    return M_forb
