"""
Brick B: Neural-Guided IRED Energy-Based CSP & Resource-Scheduling Planner (`ebt_jepa/ebm_csp.py`).

Solves global non-Horn combinatorial + continuous-constraint optimization problems where
BOTH autoregressive LLMs (`AR / CoT`) AND deterministic Horn forward-chaining (`Cosine-FC`)
are physically blind: **Weighted Datacenter Resource-Scheduling / Frustrated Potts CSP**:
  - Hard conflict edges `A_hard` (`c_u != c_v`, 0 violations required)
  - Hard forbidden-slot barriers `M_forb` (0 violations required)
  - Hard continuous server/slot capacity limits `sum_{u: c_u=c} w_u <= cap_c` (NP-hard
    bin-packing coupled with graph coloring — where discrete single-flip SA hits 2-swap
    barriers and DSATUR Branch-and-Bound hits its exponential wall on `N = 24..48`!)
  - Continuous soft unary preferences `U in R^{N x K}` + quadratic rack-distance
    communication cost `0.5 * sum_{u,v} A_comm[u,v] * D_rack[c_u, c_v]` (or soft affinity
    `A_aff` when `D_rack = 1 - I`)

Architecture (Size-Invariant, Node-Permutation-Equivariant, Zero-Init Residual, Label-Free):
  1. **Differentiable Physical Hamiltonian on the Simplex `Delta^{N x K}`:**
       `E_hard_exact(P) = 0.5 * <P, A_hard P> + <M_forb, P> + sum_c ReLU(sum_u w_u P_{u,c} - cap_c - 1e-5)` (L1 overflow in `evaluate_csp_batch_probs`)
       Physics unroll differentiates a smooth L2 capacity barrier `0.5 * sum_c ReLU(load_c - cap_c)^2` (scaled by `2.5` in `g_hard`).
       `E_soft(P) = <U, P> + 0.5 * Tr(P^T A_comm P D_rack)`
     Fractional probability mass `P_{u,c}` slides smoothly across servers during annealing,
     performing simultaneous multi-task swaps without crossing discrete bin-overflow walls!
  2. **Pure Physics RMS Heavy-Ball IRED-EBM (`solve_csp_physics_ired`, `0` params):**
     Via Negativa zero-parameter baseline running `M` parallel GPU-batched annealed Langevin
     RMS-normalized heavy-ball momentum + weight-decay trajectories on the simplex.
  3. **Learned Neural-Guided IRED-EBM (`NeuralEnergyCSPPlanner`, ~340K params):**
     Equivariant `init_net`-only GNN over `(A_hard, A_comm, M_forb, U, weights)` (no `step_net`;
     `d_step` is retained solely as a deprecated no-op kwarg for backwards compatibility)
     that predicts a global warm-start basin proposal trained 100% self-supervised on small graphs
     (`N in {10, 12, 14}`) to improve basin capture on unseen **OOD `N in {24, 32, 48}`**.
  4. **Brick V -> Brick B Cognitive Bridge (`derive_forbidden_mask_from_memory`):**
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
    weights: torch.Tensor | None = None  # Optional (N,) continuous task weights for bin-packing capacity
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
        wt = (self.weights.to(dev) if self.weights is not None else torch.ones(N, dtype=torch.float32, device=dev))
        # If cap is omitted, disable capacity barrier by setting cap = sum(w) + 1
        capt = (self.cap.to(dev) if self.cap is not None else torch.full((K,), float(wt.sum().item()) + 1.0, dtype=torch.float32, device=dev))
        if self.D_rack is not None:
            Dt = self.D_rack.to(dev)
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


def evaluate_csp_batch_probs(
    P: torch.Tensor,          # (..., N, K) soft probabilities or one-hot
    A_hard: torch.Tensor,     # (..., N, N) or (N, N)
    A_aff: torch.Tensor,      # (..., N, N) or (N, N)
    M_forb: torch.Tensor,     # (..., N, K) or (N, K)
    U: torch.Tensor,          # (..., N, K) or (N, K)
    weights: torch.Tensor | None = None,  # (..., N) or (N,)
    cap: torch.Tensor | None = None,      # (..., K) or (K,)
    D_rack: torch.Tensor | None = None,   # (K, K)
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Exact differentiable Hamiltonian (L1 capacity overflow):
      - `E_hard`: edge conflicts + forbidden violations + L1 capacity excess (`0.0` iff feasible!)
      - `E_soft`: unary slot costs + quadratic rack-distance communication cost (`>= 0.0`)
    Note: `_physics_ired_unroll` uses a smooth L2 capacity barrier gradient during optimization.
    """
    K = P.shape[-1]
    AhP = torch.matmul(A_hard, P)
    AcP = torch.matmul(A_aff, P)
    e_edge = 0.5 * (P * AhP).sum(dim=(-2, -1))
    e_forb = (M_forb * P).sum(dim=(-2, -1))
    if weights is not None and cap is not None:
        w_exp = weights.unsqueeze(-1)  # (..., N, 1)
        load = (w_exp * P).sum(dim=-2)  # (..., K)
        e_cap = F.relu(load - cap - 1e-5).sum(dim=-1)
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
    wt: torch.Tensor,      # (BM, N, 1)
    capt: torch.Tensor,    # (BM, 1, K)
    Dt: torch.Tensor,      # (K, K)
    *,
    n_steps: int,
    tau_start: float = 1.0,
    tau_end: float = 0.06,
    lam_start: float = 2.5,
    lam_end: float = 24.5,
    noise_scale: float = 0.22,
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

    for t in range(steps):
        frac = t / denom
        tau = float(tau_start) * ((float(tau_end) / float(tau_start)) ** frac)
        lam = float(lam_start) + (float(lam_end) - float(lam_start)) * (frac**1.3)
        sig = float(noise_scale) * (1.0 - frac)

        P = F.softmax(z / tau, dim=-1)
        if t == steps // 2:
            P_mid = P

        load = (wt * P).sum(dim=1, keepdim=True)
        g_cap = wt * F.relu(load - capt)
        g_hard = torch.bmm(Ah, P) + Mf + 2.5 * g_cap
        g_soft = Ut + torch.bmm(Ac, torch.matmul(P, Dt))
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


@torch.no_grad()
def _select_and_polish_replicas(
    c_all: torch.Tensor,   # (M, N) long on device
    Ah: torch.Tensor,      # (N, N)
    Ac: torch.Tensor,      # (N, N)
    Mf: torch.Tensor,      # (N, K)
    Ut: torch.Tensor,      # (N, K)
    wt: torch.Tensor,      # (N,)
    capt: torch.Tensor,    # (K,)
    Dt: torch.Tensor,      # (K, K)
    *,
    polish_passes: int = 0,
) -> tuple[list[int], float, float]:
    """Exact discrete physical scoring + optional fast GPU 1-node coordinate descent across `M` replicas."""
    M, N = c_all.shape
    K = Ut.shape[1]
    c = c_all.clone()

    if polish_passes > 0:
        P_oh = F.one_hot(c, num_classes=K).float()  # (M, N, K)
        loads = (wt.view(1, N, 1) * P_oh).sum(dim=1)  # (M, K)
        for _ in range(int(polish_passes)):
            changed = False
            for u in range(N):
                wu = float(wt[u].item())
                old_oh = P_oh[:, u, :]  # (M, K)
                loads_wo = loads - wu * old_oh  # (M, K)
                # Capacity excess if node u moves to slot k (only slot k increases by wu; other slots unchanged)
                base_ex = F.relu(loads_wo - capt.unsqueeze(0) - 1e-5)  # (M, K)
                add_ex = F.relu(loads_wo + wu - capt.unsqueeze(0) - 1e-5) - base_ex  # (M, K)
                tot_cap_ex = base_ex.sum(dim=-1, keepdim=True) + add_ex  # (M, K)

                h_u = torch.matmul(Ah[u], P_oh) + Mf[u].unsqueeze(0) + tot_cap_ex
                # Communication cost if node u takes slot k: (Ac[u] @ P_oh) @ Dt
                s_u = Ut[u].unsqueeze(0) + torch.matmul(torch.matmul(Ac[u], P_oh), Dt)
                score_u = (h_u > 1e-4).float() * 1e6 + h_u * 1e4 + s_u
                new_cu = score_u.argmin(dim=-1)
                if not torch.equal(new_cu, c[:, u]):
                    changed = True
                    new_oh = F.one_hot(new_cu, num_classes=K).float()
                    loads = loads_wo + wu * new_oh
                    c[:, u] = new_cu
                    P_oh[:, u, :] = new_oh
            if not changed:
                break

    P_oh = F.one_hot(c, num_classes=K).float()
    hv, sc = evaluate_csp_batch_probs(P_oh, Ah, Ac, Mf, Ut, wt, capt, Dt)
    score = (hv > 1e-4).float() * 1e6 + hv * 1e4 + sc
    best_m = int(score.argmin().item())
    return [int(x) for x in c[best_m].tolist()], float(hv[best_m].item()), float(sc[best_m].item())


@torch.no_grad()
def solve_csp_physics_ired(
    inst: WeightedCSPInstance,
    *,
    n_replicas: int = 64,
    n_steps: int = 45,
    polish_passes: int = 0,
    seed: int | None = None,
    device: str | torch.device = "cpu",
) -> CSPSolution:
    """
    Pure Zero-Parameter Physics RMS Heavy-Ball IRED-EBM (`0` learned weights):
    Exact Via Negativa ablation baseline sharing `_physics_ired_unroll` with `NeuralEnergyCSPPlanner`!
    """
    dev = torch.device(device)
    Ah, Ac, Mf, Ut, wt, capt, Dt = inst.effective_tensors(dev)
    if dev.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    N, K = inst.n_nodes, inst.n_slots
    M = int(n_replicas)
    gen = torch.Generator(device=dev).manual_seed(int(seed)) if seed is not None else None
    if gen is not None:
        z_init = torch.randn((M, N, K), dtype=Ut.dtype, device=dev, generator=gen) * 0.25
    else:
        z_init = torch.randn((M, N, K), device=dev) * 0.25

    z_final, _, _ = _physics_ired_unroll(
        z_init,
        Ah.unsqueeze(0).expand(M, N, N),
        Ac.unsqueeze(0).expand(M, N, N),
        Mf.unsqueeze(0).expand(M, N, K),
        Ut.unsqueeze(0).expand(M, N, K),
        wt.view(1, N, 1).expand(M, N, 1),
        capt.view(1, 1, K).expand(M, 1, K),
        Dt,
        n_steps=n_steps,
        generator=gen,
    )

    c_all = z_final.argmax(dim=-1)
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
        method="pure_physics_ired_0param",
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
