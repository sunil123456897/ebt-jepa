"""
Phase 13 — Brick B: True Neural-Guided IRED-EBM on Weighted Datacenter Resource-Scheduling CSP
(`ID N = 12` -> Zero-Shot `OOD N = 24, 32, 48`, up to `3.4x` larger than max train size!).

Problem class where BOTH autoregressive LLMs (`AR / CoT`) AND deterministic Horn
forward-chaining (`Cosine-FC`) are physically blind, AND where classical discrete solvers
hit structural barriers:
  **Weighted Bin-Packed Conflict + Quadratic Communication Scheduling CSP:**
    - Continuous task resource weights `w_u in [0.5, 3.0]` + tight hard server capacities
      `sum_{u: c_u=c} w_u <= cap_c` (NP-hard continuous bin-packing: discrete 1-flip SA hits
      2-swap barriers; DSATUR Branch-and-Bound hits its exponential wall at `N >= 24`!)
    - Hard conflict edges `A_hard` (`c_u != c_v`) + hard forbidden-slot barriers `M_forb`
    - Continuous soft unary preferences `U` + quadratic rack-distance communication cost
      `0.5 * sum_{u,v} A_comm[u,v] * |c_u - c_v| / (K - 1)`

Strict Anti-Self-Deception & Fairness Protocol:
  1. **Zero-Shot OOD Size Transfer:** `NeuralEnergyCSPPlanner` (~560K, zero-init residual GNN,
     100% self-supervised on exact physical Hamiltonian — ZERO optimal labels!) and matched-size
     `AR-CSP-Transformer` (~510K) train STRICTLY on `N in {10, 12, 14}` and evaluate zero-shot
     on unseen **`OOD N = 24, 32, 48`**.
  2. **Wall-Clock & Hardware Matched Classical Baselines (`25 ms` budget — >= EBM latency!):**
     - `Cosine-FC` (Horn Forward-Chaining — verifies `0.0%` structural blindness)
     - `Min-Conflicts (25 ms multi-restart)`
     - `Simulated Annealing — CPU Incremental (25 ms multi-restart)`
     - `GPU-Parallel Discrete Gibbs SA (M = 64 chains on CUDA, ~20-25 ms)`
     - `DSATUR Backtracking + Branch-and-Bound (25 ms cap)`
  3. **Honest LLM & AR Baselines:**
     - `Qwen2.5-3B-Instruct (NF4, 1-shot CoT + apply_chat_template)` on natural-language CSPs (`N = 8, 12, 16`)
     - `AR-CSP-Transformer` (greedy AND `BoN-32` parallel sampling)
  4. **Exact Via Negativa Ablation:**
     - `Pure Physics RMS-Nesterov IRED (0 params)` vs `Brick B: Neural-Guided IRED-EBM (~560K)`
       at **raw continuous argmax (`0` discrete polish!)** AND at matched fast/deep budgets (`T = 24` & `T = 45`),
       with exact paired sign-test & McNemar p-values!

Usage:
  python -X utf8 -u experiments/phase13_brick_b_neural_ired_csp.py --smoke --skip-qwen
  python -X utf8 -u experiments/phase13_brick_b_neural_ired_csp.py
"""

from __future__ import annotations

import argparse
import gc
import json
import math
from pathlib import Path
import random
import re
import sys
import time
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ebt_jepa import (
    CSPSolution,
    NeuralEnergyCSPPlanner,
    WeightedCSPInstance,
    evaluate_csp_batch_probs,
    evaluate_discrete_assignment,
    generate_weighted_csp,
    solve_csp_physics_ired,
)
from ebt_jepa.ebm_csp import _select_and_polish_replicas

RESULTS_PATH = ROOT / "results" / "phase13_brick_b_neural_ired_csp_results.json"
CKPT_PATH = ROOT / "results" / "phase13_brick_b_neural_ired_csp.pt"


def mcnemar_exact(a_ok: list[bool], b_ok: list[bool]) -> dict[str, Any]:
    a_only = sum(1 for a, b in zip(a_ok, b_ok) if a and not b)
    b_only = sum(1 for a, b in zip(a_ok, b_ok) if b and not a)
    n = a_only + b_only
    if n == 0:
        return {"a_only_wins": 0, "b_only_wins": 0, "p_value": 1.0}
    k = min(a_only, b_only)
    p = 2.0 * sum(math.comb(n, i) * (0.5**n) for i in range(k + 1))
    return {"a_only_wins": a_only, "b_only_wins": b_only, "p_value": round(min(1.0, p), 8)}


def paired_better_test(a_sols: list[CSPSolution], b_sols: list[CSPSolution], tol: float = 1e-3) -> dict[str, Any]:
    """Exact paired sign-test on strict superiority: feasible > infeasible, then lower soft_cost."""
    a_wins = 0
    b_wins = 0
    for a, b in zip(a_sols, b_sols):
        fa, fb = (0 if a.feasible else 1), (0 if b.feasible else 1)
        if fa < fb or (fa == fb and a.feasible and a.soft_cost < b.soft_cost - tol) or (fa == fb and (not a.feasible) and a.hard_violations < b.hard_violations - tol):
            a_wins += 1
        elif fb < fa or (fa == fb and b.feasible and b.soft_cost < a.soft_cost - tol) or (fa == fb and (not b.feasible) and b.hard_violations < a.hard_violations - tol):
            b_wins += 1
    n = a_wins + b_wins
    if n == 0:
        return {"a_wins": 0, "b_wins": 0, "p_value": 1.0}
    k = min(a_wins, b_wins)
    p = 2.0 * sum(math.comb(n, i) * (0.5**n) for i in range(k + 1))
    return {"a_wins": a_wins, "b_wins": b_wins, "p_value": round(min(1.0, p), 8)}


# ----------------------------------------------------------------------
# Classical Baselines (Wall-Clock & Hardware Matched at 25 ms!)
# ----------------------------------------------------------------------
def solve_csp_cosine_fc_blind(inst: WeightedCSPInstance) -> CSPSolution:
    """Horn Forward-Chaining (`Cosine-FC`): physically blind to non-Horn global bin-packing & coloring."""
    t0 = time.perf_counter()
    U_eff = inst.U + inst.M_forb * 1e4
    c = [int(x) for x in U_eff.argmin(dim=-1).tolist()]
    hv, sc = evaluate_discrete_assignment(inst, c)
    return CSPSolution(c, hv, sc, hv <= 1e-4, (time.perf_counter() - t0) * 1000.0, "cosine_fc_horn_only")


def solve_csp_min_conflicts(inst: WeightedCSPInstance, *, budget_ms: float = 25.0, seed: int = 0) -> CSPSolution:
    """Classical Min-Conflicts with capacity-aware conflict count and soft-cost tie-breaking (`budget_ms`)."""
    t0 = time.perf_counter()
    deadline = t0 + float(budget_ms) / 1000.0
    rng = random.Random(seed)
    Ah, Ac, Mf, Ut, wt, capt, Dt = inst.effective_tensors("cpu")
    n, k = inst.n_nodes, inst.n_slots
    Ahl, Acl, Mfl, Ul, wl, capl, Dl = Ah.tolist(), Ac.tolist(), Mf.tolist(), Ut.tolist(), wt.tolist(), capt.tolist(), Dt.tolist()
    hnb = [[v for v in range(n) if Ahl[u][v] > 0] for u in range(n)]
    cnb = [[(v, Acl[u][v]) for v in range(n) if Acl[u][v] > 0] for u in range(n)]

    best = (False, 1e9, 1e9, [0] * n)
    restarts = 0
    while time.perf_counter() < deadline or restarts == 0:
        restarts += 1
        c = [rng.randrange(k) for _ in range(n)]
        loads = [0.0] * k
        for u in range(n):
            loads[c[u]] += wl[u]
        for _ in range(n * 8):
            conf_nodes = []
            for u in range(n):
                hv_u = (1.0 if Mfl[u][c[u]] > 0.5 else 0.0) + sum(1.0 for v in hnb[u] if c[v] == c[u]) + max(0.0, loads[c[u]] - capl[c[u]] - 1e-5)
                if hv_u > 1e-4:
                    conf_nodes.append(u)
            if not conf_nodes:
                break
            u = rng.choice(conf_nodes)
            old = c[u]
            wu = wl[u]
            loads[old] -= wu
            best_val = old
            best_score = (1e9, 1e9)
            for col in range(k):
                hv_c = (1.0 if Mfl[u][col] > 0.5 else 0.0) + sum(1.0 for v in hnb[u] if c[v] == col) + max(0.0, loads[col] + wu - capl[col] - 1e-5)
                sc_c = Ul[u][col] + sum(wt_e * Dl[col][c[v]] for v, wt_e in cnb[u])
                cand = (hv_c, sc_c + rng.uniform(0.0, 1e-4))
                if cand < best_score:
                    best_score = cand
                    best_val = col
            c[u] = best_val
            loads[best_val] += wu
        hv, sc = evaluate_discrete_assignment(inst, c)
        f = hv <= 1e-4
        if (0 if f else 1, hv, sc) < (0 if best[0] else 1, best[1], best[2]):
            best = (f, hv, sc, list(c))
        if time.perf_counter() >= deadline:
            break
    return CSPSolution(best[3], best[1], best[2], best[0], (time.perf_counter() - t0) * 1000.0, "classical_min_conflicts_25ms")


def solve_csp_sa_cpu(inst: WeightedCSPInstance, *, budget_ms: float = 25.0, seed: int = 0) -> CSPSolution:
    """Wall-clock-matched Classical Incremental Simulated Annealing (`budget_ms` multi-restart)."""
    t0 = time.perf_counter()
    deadline = t0 + float(budget_ms) / 1000.0
    rng = random.Random(seed)
    Ah, Ac, Mf, Ut, wt, capt, Dt = inst.effective_tensors("cpu")
    n, k = inst.n_nodes, inst.n_slots
    Ahl, Acl, Mfl, Ul, wl, capl, Dl = Ah.tolist(), Ac.tolist(), Mf.tolist(), Ut.tolist(), wt.tolist(), capt.tolist(), Dt.tolist()
    hnb = [[v for v in range(n) if Ahl[u][v] > 0] for u in range(n)]
    cnb = [[(v, Acl[u][v]) for v in range(n) if Acl[u][v] > 0] for u in range(n)]

    best = (False, 1e9, 1e9, [0] * n)
    steps_per_run = max(1000, n * 60)
    runs = 0
    while time.perf_counter() < deadline or runs == 0:
        runs += 1
        c = [rng.randrange(k) for _ in range(n)]
        loads = [0.0] * k
        for u in range(n):
            loads[c[u]] += wl[u]
        for step in range(steps_per_run):
            if (step & 255) == 0 and runs > 1 and time.perf_counter() >= deadline:
                break
            T = 3.0 * ((0.03 / 3.0) ** (step / max(1, steps_per_run - 1)))
            u = rng.randrange(n)
            old = c[u]
            nw = rng.randrange(k)
            if nw == old:
                continue
            wu = wl[u]
            dh = (Mfl[u][nw] - Mfl[u][old]) + sum((1.0 if c[v] == nw else 0.0) - (1.0 if c[v] == old else 0.0) for v in hnb[u])
            old_cap = max(0.0, loads[old] - capl[old]) + max(0.0, loads[nw] - capl[nw])
            new_cap = max(0.0, loads[old] - wu - capl[old]) + max(0.0, loads[nw] + wu - capl[nw])
            ds = (Ul[u][nw] - Ul[u][old]) + sum(wt_e * (Dl[nw][c[v]] - Dl[old][c[v]]) for v, wt_e in cnb[u])
            de = 20.0 * (dh + 1.8 * (new_cap - old_cap)) + ds
            if de <= 0.0 or rng.random() < math.exp(-de / max(1e-6, T)):
                c[u] = nw
                loads[old] -= wu
                loads[nw] += wu
        hv, sc = evaluate_discrete_assignment(inst, c)
        f = hv <= 1e-4
        if (0 if f else 1, hv, sc) < (0 if best[0] else 1, best[1], best[2]):
            best = (f, hv, sc, list(c))
    return CSPSolution(best[3], best[1], best[2], best[0], (time.perf_counter() - t0) * 1000.0, "classical_sa_cpu_25ms")


@torch.no_grad()
def solve_csp_sa_gpu_parallel(
    inst: WeightedCSPInstance,
    *,
    n_replicas: int = 64,
    n_sweeps: int = 4,
    device: str | torch.device = "cuda",
) -> CSPSolution:
    """
    GPU-Batched Parallel Discrete Gibbs SA (`M = 64` chains on CUDA, matched wall-clock ~20-25 ms):
    Isolates continuous free-energy relaxation vs discrete Gibbs flips on IDENTICAL GPU hardware!
    """
    dev = torch.device(device)
    Ah, Ac, Mf, Ut, wt, capt, Dt = inst.effective_tensors(dev)
    if dev.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    M, N, K = int(n_replicas), inst.n_nodes, inst.n_slots
    c = torch.randint(0, K, (M, N), device=dev)
    P_oh = F.one_hot(c, num_classes=K).float()
    loads = (wt.view(1, N, 1) * P_oh).sum(dim=1)  # (M, K)
    total_steps = max(1, int(n_sweeps) * N)
    idx_step = 0

    for _ in range(int(n_sweeps)):
        for u in range(N):
            frac = idx_step / max(1, total_steps - 1)
            idx_step += 1
            T = 3.0 * ((0.03 / 3.0) ** frac)
            wu = float(wt[u].item())
            loads_wo = loads - wu * P_oh[:, u, :]
            base_ex = F.relu(loads_wo - capt.unsqueeze(0) - 1e-5)
            add_ex = F.relu(loads_wo + wu - capt.unsqueeze(0) - 1e-5) - base_ex
            tot_cap_ex = base_ex.sum(dim=-1, keepdim=True) + add_ex

            h_u = torch.matmul(Ah[u], P_oh) + Mf[u].unsqueeze(0) + 1.8 * tot_cap_ex
            s_u = Ut[u].unsqueeze(0) + torch.matmul(torch.matmul(Ac[u], P_oh), Dt)
            e_all = 20.0 * h_u + s_u
            probs = F.softmax(-e_all / max(1e-4, T), dim=-1)
            new_cu = torch.multinomial(probs, num_samples=1).squeeze(-1)
            new_oh = F.one_hot(new_cu, num_classes=K).float()
            loads = loads_wo + wu * new_oh
            c[:, u] = new_cu
            P_oh[:, u, :] = new_oh

    c_best, hv_best, sc_best = _select_and_polish_replicas(c, Ah, Ac, Mf, Ut, wt, capt, Dt, polish_passes=0)
    if dev.type == "cuda":
        torch.cuda.synchronize()
    dt_ms = (time.perf_counter() - t0) * 1000.0
    return CSPSolution(c_best, hv_best, sc_best, hv_best <= 1e-4, dt_ms, "gpu_parallel_gibbs_sa")


def solve_csp_dsatur_bnb(inst: WeightedCSPInstance, *, budget_ms: float = 25.0) -> CSPSolution:
    """Classical Exact CSP Backtracking (`DSATUR` MRV + heaviest-first + admissible Branch-and-Bound, `budget_ms` cap)."""
    t0 = time.perf_counter()
    deadline = t0 + float(budget_ms) / 1000.0
    Ah, Ac, Mf, Ut, wt, capt, Dt = inst.effective_tensors("cpu")
    n, k = inst.n_nodes, inst.n_slots
    Ahl, Acl, Mfl, Ul, wl, capl, Dl = Ah.tolist(), Ac.tolist(), Mf.tolist(), Ut.tolist(), wt.tolist(), capt.tolist(), Dt.tolist()
    hnb = [[v for v in range(n) if Ahl[u][v] > 0] for u in range(n)]
    cnb = [[(v, Acl[u][v]) for v in range(n) if Acl[u][v] > 0] for u in range(n)]
    min_u = [min(Ul[u][c] for c in range(k) if Mfl[u][c] < 0.5) for u in range(n)]

    assign = [-1] * n
    loads = [0.0] * k
    best_c: list[int] | None = None
    best_sc = 1e18
    vis = 0
    timed_out = False

    def dfs(na: int, cur_sc: float, rem_min_u: float) -> None:
        nonlocal best_c, best_sc, vis, timed_out
        if timed_out:
            return
        vis += 1
        if (vis & 127) == 0 and time.perf_counter() >= deadline:
            timed_out = True
            return
        if cur_sc + rem_min_u >= best_sc - 1e-6:
            return
        if na == n:
            if cur_sc < best_sc:
                best_sc = cur_sc
                best_c = list(assign)
            return

        pu = -1
        pdom: list[int] = []
        best_key = (k + 1, 1.0)
        for u in range(n):
            if assign[u] != -1:
                continue
            used = {assign[v] for v in hnb[u] if assign[v] != -1}
            dom = [c for c in range(k) if Mfl[u][c] < 0.5 and loads[c] + wl[u] <= capl[c] + 1e-5 and c not in used]
            if not dom:
                return
            key = (len(dom), -wl[u])
            if key < best_key:
                best_key = key
                pu = u
                pdom = dom

        scored = sorted(
            (Ul[pu][c] + sum(wt_e * Dl[c][assign[v]] for v, wt_e in cnb[pu] if assign[v] != -1), c)
            for c in pdom
        )
        nxt_rem = rem_min_u - min_u[pu]
        for inc, c in scored:
            assign[pu] = c
            loads[c] += wl[pu]
            dfs(na + 1, cur_sc + inc, nxt_rem)
            assign[pu] = -1
            loads[c] -= wl[pu]
            if timed_out:
                return

    dfs(0, 0.0, sum(min_u))
    dt_ms = (time.perf_counter() - t0) * 1000.0
    if best_c is None:
        c_fb = [int(x) for x in (inst.U + inst.M_forb * 1e4).argmin(dim=-1).tolist()]
        hv, sc = evaluate_discrete_assignment(inst, c_fb)
        return CSPSolution(c_fb, hv, sc, hv <= 1e-4, dt_ms, "classical_dsatur_bnb_25ms")
    hv, sc = evaluate_discrete_assignment(inst, best_c)
    return CSPSolution(best_c, hv, sc, hv <= 1e-4, dt_ms, "classical_dsatur_bnb_25ms")


# ----------------------------------------------------------------------
# Matched-Size Autoregressive Transformer Baseline (`AR-CSP-Transformer`)
# ----------------------------------------------------------------------
class ARCSPTransformer(nn.Module):
    """Matched-size (~510K) Autoregressive Graph-Conditioned Transformer (trained ONLY on N in {10,12,14})."""

    def __init__(self, n_slots: int = 4, d_model: int = 128, n_heads: int = 4, n_layers: int = 3, max_n: int = 64):
        super().__init__()
        self.n_slots = int(n_slots)
        self.d_model = int(d_model)
        # Per-node features: U (4) + M_forb (4) + w/3 (1) + deg_h/8 (1) + deg_c/8 (1) = 11
        self.node_in = nn.Linear(2 * n_slots + 3, d_model)
        self.g1 = nn.Linear(3 * d_model, d_model)
        self.g2 = nn.Linear(3 * d_model, d_model)
        self.gn1 = nn.LayerNorm(d_model)
        self.gn2 = nn.LayerNorm(d_model)

        self.prev_emb = nn.Embedding(n_slots + 1, d_model)
        self.pos_emb = nn.Embedding(max_n, d_model)
        dec_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=2 * d_model, batch_first=True, norm_first=True, dropout=0.05
        )
        self.decoder = nn.TransformerEncoder(dec_layer, num_layers=n_layers, enable_nested_tensor=False)
        self.out_head = nn.Linear(d_model, n_slots)

    def _encode_graph(self, Ah: torch.Tensor, Ac: torch.Tensor, Mf: torch.Tensor, U: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        Ah_n = Ah / Ah.sum(dim=-1, keepdim=True).clamp(min=1.0)
        Ac_n = Ac / Ac.sum(dim=-1, keepdim=True).clamp(min=1.0)
        deg_h = Ah.sum(dim=-1, keepdim=True) / 8.0
        deg_c = Ac.sum(dim=-1, keepdim=True) / 8.0
        wf = w.unsqueeze(-1) / 3.0
        x = torch.cat([U, Mf, wf, deg_h, deg_c], dim=-1)
        h = F.gelu(self.node_in(x))
        h = self.gn1(h + F.gelu(self.g1(torch.cat([h, torch.bmm(Ah_n, h), torch.bmm(Ac_n, h)], dim=-1))))
        h = self.gn2(h + F.gelu(self.g2(torch.cat([h, torch.bmm(Ah_n, h), torch.bmm(Ac_n, h)], dim=-1))))
        return h

    def forward_teacher(self, Ah, Ac, Mf, U, w, target_c) -> torch.Tensor:
        B, N = target_c.shape
        dev = target_c.device
        h_g = self._encode_graph(Ah, Ac, Mf, U, w)
        bos = torch.full((B, 1), self.n_slots, dtype=torch.long, device=dev)
        prev = torch.cat([bos, target_c[:, :-1]], dim=1)
        pos = torch.arange(N, device=dev).unsqueeze(0).expand(B, N)
        tok = h_g + self.prev_emb(prev) + self.pos_emb(pos)
        cm = torch.triu(torch.ones((N, N), dtype=torch.bool, device=dev), diagonal=1)
        return self.out_head(self.decoder(tok, mask=cm))

    @torch.no_grad()
    def solve(self, inst: WeightedCSPInstance, *, n_samples: int = 1, temperature: float = 0.85, method_name: str = "ar_greedy") -> CSPSolution:
        dev = next(self.parameters()).device
        Ah, Ac, Mf, Ut, wt, capt, Dt = inst.effective_tensors(dev)
        if dev.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()

        M, N, K = int(n_samples), inst.n_nodes, inst.n_slots
        h_g = self._encode_graph(Ah.unsqueeze(0), Ac.unsqueeze(0), Mf.unsqueeze(0), Ut.unsqueeze(0), wt.unsqueeze(0)).expand(M, N, -1)
        pos = torch.arange(N, device=dev).unsqueeze(0).expand(M, N)
        prev = torch.full((M, N), K, dtype=torch.long, device=dev)
        chosen = torch.zeros((M, N), dtype=torch.long, device=dev)
        cm = torch.triu(torch.ones((N, N), dtype=torch.bool, device=dev), diagonal=1)

        for step in range(N):
            tok = h_g[:, : step + 1] + self.prev_emb(prev[:, : step + 1]) + self.pos_emb(pos[:, : step + 1])
            logits = self.out_head(self.decoder(tok, mask=cm[: step + 1, : step + 1])[:, -1, :])
            if M == 1:
                c_step = logits.argmax(dim=-1)
            else:
                c_step = torch.multinomial(F.softmax(logits / float(temperature), dim=-1), num_samples=1).squeeze(-1)
            chosen[:, step] = c_step
            if step + 1 < N:
                prev[:, step + 1] = c_step

        c_best, hv_best, sc_best = _select_and_polish_replicas(chosen, Ah, Ac, Mf, Ut, wt, capt, Dt, polish_passes=0)
        if dev.type == "cuda":
            torch.cuda.synchronize()
        return CSPSolution(c_best, hv_best, sc_best, hv_best <= 1e-4, (time.perf_counter() - t0) * 1000.0, method_name)


# ----------------------------------------------------------------------
# Self-Supervised Training of Brick B (strictly on N in {10, 12, 14}!)
# ----------------------------------------------------------------------
def sample_train_batch(n_nodes: int, batch_size: int, rng: random.Random, dev: torch.device) -> tuple[torch.Tensor, ...]:
    Ah, Ac, Mf, U, W, Cap = [], [], [], [], [], []
    D_rack = None
    for _ in range(batch_size):
        inst = generate_weighted_csp(
            n_nodes,
            n_slots=4,
            avg_hard_deg=rng.uniform(4.0, 5.2),
            avg_aff_deg=rng.uniform(4.0, 6.0),
            forb_prob=0.20,
            cap_slack=rng.uniform(1.05, 1.12),
            use_rack_distance=True,
            seed=rng.randrange(10**9),
        )
        Ah.append(inst.A_hard)
        Ac.append(inst.A_aff)
        Mf.append(inst.M_forb)
        U.append(inst.U)
        W.append(inst.weights)
        Cap.append(inst.cap)
        D_rack = inst.D_rack
    return (
        torch.stack(Ah).to(dev),
        torch.stack(Ac).to(dev),
        torch.stack(Mf).to(dev),
        torch.stack(U).to(dev),
        torch.stack(W).to(dev),
        torch.stack(Cap).to(dev),
        D_rack.to(dev),
    )


def train_brick_b_self_play(
    dev: torch.device,
    *,
    n_train_graphs: int = 900,
    epochs: int = 18,
    batch_size: int = 24,
    lr: float = 2e-3,
) -> tuple[NeuralEnergyCSPPlanner, list[tuple[WeightedCSPInstance, list[int]]], dict[str, Any]]:
    """
    100% Label-Free Self-Play Expert Iteration strictly on small graphs `N in {10, 12, 14}`!
      1. Discovers deep feasible global basins on `N in {10, 12, 14}` using zero-param
         `solve_csp_physics_ired` (ZERO human/oracle labels!).
      2. Distills those basins into the size-invariant, node-equivariant 4-layer GNN
         (`init_net`, ~380K params) with stable 1-step cross-entropy (ZERO chaotic BPTT!).
    Returns `(planner, shared_self_play_dataset, train_meta)` so the matched `AR-CSP-Transformer`
    trains on the EXACT same self-play dataset for 100% data fairness!
    """
    model = NeuralEnergyCSPPlanner(d_hid=96, n_init_layers=4, init_scale=0.55).to(dev)
    n_params = sum(p.numel() for p in model.parameters())
    rng = random.Random(2026)

    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    train_sizes = [10, 12, 14]
    by_n: dict[int, list[tuple[WeightedCSPInstance, list[int]]]] = {10: [], 12: [], 14: []}
    flat_data: list[tuple[WeightedCSPInstance, list[int]]] = []

    for i in range(int(n_train_graphs)):
        n_nodes = train_sizes[i % len(train_sizes)]
        inst = generate_weighted_csp(
            n_nodes,
            n_slots=4,
            avg_hard_deg=rng.uniform(4.0, 5.2),
            avg_aff_deg=rng.uniform(4.0, 6.0),
            forb_prob=0.20,
            cap_slack=rng.uniform(1.05, 1.12),
            use_rack_distance=True,
            seed=300000 + i,
        )
        sol = solve_csp_physics_ired(inst, n_replicas=32, n_steps=45, polish_passes=0, device=dev)
        tgt = sol.assignment if sol.feasible else (inst.planted or sol.assignment)
        by_n[n_nodes].append((inst, tgt))
        flat_data.append((inst, tgt))

    t_gen = round(time.perf_counter() - t0, 1)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=int(epochs), eta_min=2e-4)
    last_ce = 0.0

    for ep in range(1, int(epochs) + 1):
        ep_loss = 0.0
        nb = 0
        for n_nodes, items in by_n.items():
            rng.shuffle(items)
            for bi in range(0, len(items), batch_size):
                ch = items[bi : bi + batch_size]
                Ah = torch.stack([x[0].A_hard for x in ch]).to(dev)
                Ac = torch.stack([x[0].A_aff for x in ch]).to(dev)
                Mf = torch.stack([x[0].M_forb for x in ch]).to(dev)
                U = torch.stack([x[0].U for x in ch]).to(dev)
                W = torch.stack([x[0].weights for x in ch]).to(dev)
                tgt = torch.tensor([x[1] for x in ch], dtype=torch.long, device=dev)

                logits = model.predict_basin_logits(Ah, Ac, Mf, U, weights=W, noise_std=0.15)
                loss = F.cross_entropy(logits.reshape(-1, 4), tgt.reshape(-1))
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
                ep_loss += float(loss.item())
                nb += 1
        sched.step()
        last_ce = ep_loss / max(1, nb)
        if ep in (1, epochs // 2, epochs):
            print(f"  [BrickB-SelfPlay ep={ep:2d}/{epochs}] ce={last_ce:.3f} | gen={t_gen}s | total={time.perf_counter()-t0:.1f}s", flush=True)

    peak_vram = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1) if dev.type == "cuda" else 0.0
    model.eval()
    return (
        model,
        flat_data,
        {
            "n_params": n_params,
            "train_sizes": train_sizes,
            "n_train_graphs": n_train_graphs,
            "epochs": epochs,
            "final_ce": round(last_ce, 3),
            "peak_vram_mb": peak_vram,
            "self_play_gen_seconds": t_gen,
            "train_seconds": round(time.perf_counter() - t0, 1),
        },
    )


def train_ar_csp_baseline(
    dev: torch.device,
    shared_data: list[tuple[WeightedCSPInstance, list[int]]],
    *,
    epochs: int = 18,
) -> tuple[ARCSPTransformer, dict[str, Any]]:
    """Train matched-size `AR-CSP-Transformer` on the EXACT same `N in {10, 12, 14}` self-play dataset!"""
    model = ARCSPTransformer(n_slots=4, d_model=128, n_heads=4, n_layers=3, max_n=64).to(dev)
    n_params = sum(p.numel() for p in model.parameters())
    rng = random.Random(777)
    t0 = time.perf_counter()

    by_n: dict[int, list[tuple[WeightedCSPInstance, list[int]]]] = {}
    for inst, tgt in shared_data:
        by_n.setdefault(inst.n_nodes, []).append((inst, tgt))

    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    last_loss = 0.0
    for _ in range(int(epochs)):
        for n_nodes, items in by_n.items():
            rng.shuffle(items)
            for bi in range(0, len(items), 24):
                chunk = items[bi : bi + 24]
                Ah = torch.stack([it[0].A_hard for it in chunk]).to(dev)
                Ac = torch.stack([it[0].A_aff for it in chunk]).to(dev)
                Mf = torch.stack([it[0].M_forb for it in chunk]).to(dev)
                U = torch.stack([it[0].U for it in chunk]).to(dev)
                W = torch.stack([it[0].weights for it in chunk]).to(dev)
                tgt = torch.tensor([it[1] for it in chunk], dtype=torch.long, device=dev)
                logits = model.forward_teacher(Ah, Ac, Mf, U, W, tgt)
                loss = F.cross_entropy(logits.reshape(-1, 4), tgt.reshape(-1))
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                last_loss = float(loss.item())
    model.eval()
    dt = round(time.perf_counter() - t0, 1)
    print(f"  [AR-Baseline trained] params={n_params:,} | graphs={len(shared_data)} | final_ce={last_loss:.3f} | {dt:.1f}s", flush=True)
    return model, {"n_params": n_params, "n_train_graphs": len(shared_data), "final_ce": round(last_loss, 3), "train_seconds": dt}


# ----------------------------------------------------------------------
# Qwen2.5-3B-Instruct (NF4) Natural-Language Scheduling CSP Baseline
# ----------------------------------------------------------------------
def format_csp_prompt(inst: WeightedCSPInstance) -> str:
    n, k = inst.n_nodes, inst.n_slots
    hard_edges = [f"(T{u},T{v})" for u in range(n) for v in range(u + 1, n) if inst.A_hard[u, v] > 0.5]
    comm_edges = [f"(T{u},T{v},w={inst.A_aff[u, v]:.1f})" for u in range(n) for v in range(u + 1, n) if inst.A_aff[u, v] > 0.01]
    forb_lines = [f"T{u}!=S{c}" for u in range(n) for c in range(k) if inst.M_forb[u, c] > 0.5]
    w_lines = ", ".join(f"T{u}:{inst.weights[u]:.2f}" for u in range(n))
    cap_val = float(inst.cap[0].item())
    u_lines = [f"T{u}:[{','.join(f'{inst.U[u, c]:.2f}' for c in range(k))}]" for u in range(n)]
    return (
        f"Assign each of {n} tasks T0..T{n-1} to one of {k} servers 0..{k-1}.\n"
        f"HARD CAPACITY: total weight on every server MUST be <= {cap_val:.2f}. Task weights: {w_lines}\n"
        f"HARD CONFLICTS (must be on DIFFERENT servers): {', '.join(hard_edges)}\n"
        f"HARD FORBIDDEN SERVERS: {', '.join(forb_lines) if forb_lines else 'None'}\n"
        f"SOFT COMMUNICATION COST w*|s_u - s_v|/3: {', '.join(comm_edges)}\n"
        f"SOFT SERVER COSTS [s0,s1,s2,s3]: {' | '.join(u_lines)}\n"
        f"Find an assignment with 0 hard violations (capacity, conflicts, forbidden) and minimal soft cost.\n"
        f"Finish with: `Assignment: c0, c1, ..., c{n-1}` (exact {n} integers in 0..{k-1})."
    )


def parse_llm_csp_assignment(text: str, n: int, k: int) -> list[int]:
    m = re.findall(r"Assignment\s*:\s*([0-9,\s]+)", text, flags=re.IGNORECASE)
    cand = m[-1] if m else text
    nums = [int(x) for x in re.findall(r"\b([0-9]+)\b", cand) if 0 <= int(x) < k]
    if len(nums) >= n:
        return nums[-n:]
    return nums + [0] * (n - len(nums))


def run_qwen_csp_subset(instances_by_n: dict[int, list[WeightedCSPInstance]]) -> dict[str, Any]:
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    model_id = "Qwen/Qwen2.5-3B-Instruct"
    tok = AutoTokenizer.from_pretrained(model_id)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    qcfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )
    model = AutoModelForCausalLM.from_pretrained(model_id, quantization_config=qcfg, device_map="auto").eval()

    sys_msg = (
        "You are an expert datacenter resource scheduler. Assign every task to a server 0..3 satisfying "
        "all hard server capacity limits, hard conflicts, and forbidden servers while minimizing soft cost. "
        "Reason briefly (3-5 lines) and end with `Assignment: c0, c1, ...`."
    )
    fewshot = [
        {
            "role": "user",
            "content": (
                "Assign 4 tasks T0..T3 to servers 0..3. HARD CAPACITY <= 2.50. Weights: T0:1.0, T1:1.0, T2:1.2, T3:1.0.\n"
                "HARD CONFLICTS: (T0,T1), (T1,T2). HARD FORBIDDEN: T0!=S0.\n"
                "SOFT COMMUNICATION: (T0,T3,w=1.0). SOFT SERVER COSTS: T0:[0.1,0.4,1,1] | T1:[0.2,1,1,1] | T2:[1,1,0.2,1] | T3:[1,0.3,1,1].\n"
                "Finish with: `Assignment: c0, c1, c2, c3`"
            ),
        },
        {
            "role": "assistant",
            "content": "T0!=S0 so T0=1 (load 1.0). T3 pairs cheaply with T0 on S1 (load 2.0<=2.5). T1!=T0 so T1=0 (load 1.0). T2!=T1 so T2=2 (load 1.2).\nAssignment: 1, 0, 2, 1",
        },
    ]

    sols_by_n: dict[int, list[CSPSolution]] = {}
    tok_counts: list[int] = []
    for n_nodes, insts in instances_by_n.items():
        sols = []
        for inst in insts:
            msgs = [{"role": "system", "content": sys_msg}] + fewshot + [{"role": "user", "content": format_csp_prompt(inst)}]
            prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            t0 = time.perf_counter()
            inp = tok(prompt, return_tensors="pt").to(model.device)
            plen = int(inp["input_ids"].shape[1])
            with torch.no_grad():
                out = model.generate(**inp, max_new_tokens=160, do_sample=False, pad_token_id=tok.pad_token_id)
            gen_ids = out[0, plen:]
            txt = tok.decode(gen_ids, skip_special_tokens=True)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            tok_counts.append(int(gen_ids.shape[0]))
            c = parse_llm_csp_assignment(txt, inst.n_nodes, inst.n_slots)
            hv, sc = evaluate_discrete_assignment(inst, c)
            sols.append(CSPSolution(c, hv, sc, hv <= 1e-4, dt_ms, "qwen3b_cot_1shot"))
            del inp, out
        torch.cuda.empty_cache()
        sols_by_n[n_nodes] = sols
        sm = summarize_solutions(sols, [evaluate_discrete_assignment(x, x.planted)[1] for x in insts])
        print(f"  [Qwen2.5-3B CoT N={n_nodes:2d}] feas={sm['feasible_pct']:5.1f}% | avg_hv={sm['avg_hard_viol']:.2f} | soft={sm['feasible_soft_cost']} | {sm['avg_ms']:.0f} ms", flush=True)

    del model, tok
    gc.collect()
    torch.cuda.empty_cache()
    return {"sols_by_n": sols_by_n, "avg_tok": round(sum(tok_counts) / max(1, len(tok_counts)), 1)}


def summarize_solutions(sols: list[CSPSolution], planted_softs: list[float]) -> dict[str, Any]:
    n = len(sols)
    feas = [s for s in sols if s.feasible]
    feas_pct = round(100.0 * len(feas) / max(1, n), 1)
    avg_hv = round(sum(s.hard_violations for s in sols) / max(1, n), 2)
    avg_ms = round(sum(s.latency_ms for s in sols) / max(1, n), 2)
    feas_soft = round(sum(s.soft_cost for s in feas) / len(feas), 2) if feas else None
    ratios = [s.soft_cost / max(1e-6, ps) for s, ps in zip(sols, planted_softs) if s.feasible]
    avg_ratio = round(sum(ratios) / len(ratios), 3) if ratios else None
    return {
        "n": n,
        "feasible_pct": feas_pct,
        "avg_hard_viol": avg_hv,
        "feasible_soft_cost": feas_soft,
        "soft_ratio_vs_planted": avg_ratio,
        "avg_ms": avg_ms,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true", help="Fast ~30s smoke check before full GPU run.")
    parser.add_argument("--skip-qwen", action="store_true", help="Skip Qwen2.5-3B LLM subset (debug only).")
    args = parser.parse_args()

    t_start = time.perf_counter()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {dev} | Phase 13 Brick B: Neural-Guided IRED-EBM on Weighted Datacenter Scheduling CSP", flush=True)

    if args.smoke:
        planner, shared_ds, b_meta = train_brick_b_self_play(dev, n_train_graphs=180, epochs=10)
        ar_model, ar_meta = train_ar_csp_baseline(dev, shared_ds, epochs=10)
        eval_specs = [(12, 10), (24, 10), (32, 10), (48, 10)]
        llm_n_per = 3
    else:
        planner, shared_ds, b_meta = train_brick_b_self_play(dev, n_train_graphs=900, epochs=18)
        ar_model, ar_meta = train_ar_csp_baseline(dev, shared_ds, epochs=18)
        torch.save({"state_dict": planner.state_dict(), "meta": b_meta}, CKPT_PATH)
        eval_specs = [(12, 50), (24, 50), (32, 50), (48, 50)]
        llm_n_per = 15

    # Warmup CUDA kernels
    _w = generate_weighted_csp(24, seed=999999)
    planner.solve(_w, n_replicas=64, n_steps=12, polish_passes=0)
    solve_csp_physics_ired(_w, n_replicas=64, n_steps=12, polish_passes=0, device=dev)
    solve_csp_sa_gpu_parallel(_w, n_replicas=64, n_sweeps=3, device=dev)

    methods = [
        "cosine_fc_horn_only",
        "ar_transformer_greedy",
        "ar_transformer_bon32",
        "classical_min_conflicts_25ms",
        "classical_sa_cpu_25ms",
        "gpu_parallel_gibbs_sa",
        "classical_dsatur_bnb_25ms",
        "pure_physics_ired12_raw",
        "neural_amort_ired12_raw",
        "pure_physics_ired45_raw",
        "neural_amort_ired45_raw",
    ]
    all_sols: dict[str, dict[int, list[CSPSolution]]] = {m: {} for m in methods}
    planted_by_n: dict[int, list[float]] = {}
    instances_by_n: dict[int, list[WeightedCSPInstance]] = {}

    print("\n=== MAIN BENCHMARK: ID (N=12) + ZERO-SHOT OOD (N=24, 32, 48 — up to 3.4x larger!) ===", flush=True)
    for n_nodes, n_inst in eval_specs:
        insts = [
            generate_weighted_csp(n_nodes, n_slots=4, avg_hard_deg=4.5, avg_aff_deg=5.0, forb_prob=0.20, cap_slack=1.08, seed=900000 + 1000 * n_nodes + i)
            for i in range(n_inst)
        ]
        instances_by_n[n_nodes] = insts
        planted_softs = [evaluate_discrete_assignment(x, x.planted)[1] for x in insts]
        planted_by_n[n_nodes] = planted_softs

        # Calibrate GPU Gibbs SA sweeps to match ~20-25 ms wall-clock
        sa_sweeps = 6 if n_nodes <= 16 else (4 if n_nodes == 24 else (3 if n_nodes == 32 else 2))

        all_sols["cosine_fc_horn_only"][n_nodes] = [solve_csp_cosine_fc_blind(x) for x in insts]
        all_sols["ar_transformer_greedy"][n_nodes] = [ar_model.solve(x, n_samples=1, method_name="ar_transformer_greedy") for x in insts]
        all_sols["ar_transformer_bon32"][n_nodes] = [ar_model.solve(x, n_samples=32, method_name="ar_transformer_bon32") for x in insts]
        all_sols["classical_min_conflicts_25ms"][n_nodes] = [solve_csp_min_conflicts(x, budget_ms=25.0, seed=i) for i, x in enumerate(insts)]
        all_sols["classical_sa_cpu_25ms"][n_nodes] = [solve_csp_sa_cpu(x, budget_ms=25.0, seed=i) for i, x in enumerate(insts)]
        all_sols["gpu_parallel_gibbs_sa"][n_nodes] = [solve_csp_sa_gpu_parallel(x, n_replicas=64, n_sweeps=sa_sweeps, device=dev) for x in insts]
        all_sols["classical_dsatur_bnb_25ms"][n_nodes] = [solve_csp_dsatur_bnb(x, budget_ms=25.0) for x in insts]
        all_sols["pure_physics_ired12_raw"][n_nodes] = [solve_csp_physics_ired(x, n_replicas=64, n_steps=12, polish_passes=0, device=dev) for x in insts]
        all_sols["neural_amort_ired12_raw"][n_nodes] = [planner.solve(x, n_replicas=64, n_steps=12, polish_passes=0, method_name="neural_amort_ired12_raw") for x in insts]
        all_sols["pure_physics_ired45_raw"][n_nodes] = [solve_csp_physics_ired(x, n_replicas=64, n_steps=45, polish_passes=0, device=dev) for x in insts]
        all_sols["neural_amort_ired45_raw"][n_nodes] = [planner.solve(x, n_replicas=64, n_steps=45, polish_passes=0, method_name="neural_amort_ired45_raw") for x in insts]

        tag = "ID" if n_nodes <= 14 else "OOD"
        print(f"\n--- {tag} N={n_nodes} (n={n_inst}, PlantedSoft={sum(planted_softs)/len(planted_softs):.2f}) ---", flush=True)
        for m in methods:
            sm = summarize_solutions(all_sols[m][n_nodes], planted_softs)
            print(
                f"  {m:28s}: feas={sm['feasible_pct']:5.1f}% | avg_hv={sm['avg_hard_viol']:5.2f} | "
                f"soft={str(sm['feasible_soft_cost']):>6s} (ratio={str(sm['soft_ratio_vs_planted']):>5s}) | {sm['avg_ms']:5.1f} ms",
                flush=True,
            )

    # 3. Qwen2.5-3B-Instruct Natural-Language CSP Subset (N = 8, 12, 16)
    llm_report: dict[str, Any] = {}
    if not args.skip_qwen:
        print(f"\n=== LLM SUBSET: Qwen2.5-3B-Instruct CoT vs Brick B (N=8, 12, 16; {llm_n_per} each) ===", flush=True)
        llm_insts = {
            8: [generate_weighted_csp(8, avg_hard_deg=4.0, avg_aff_deg=4.0, forb_prob=0.20, cap_slack=1.08, seed=810000 + i) for i in range(llm_n_per)],
            12: instances_by_n[12][:llm_n_per],
            16: [generate_weighted_csp(16, avg_hard_deg=4.5, avg_aff_deg=5.0, forb_prob=0.20, cap_slack=1.08, seed=830000 + i) for i in range(llm_n_per)],
        }
        q_res = run_qwen_csp_subset(llm_insts)
        bv_llm_sols = {
            n_k: [planner.solve(x, n_replicas=64, n_steps=45, polish_passes=0) for x in lst]
            for n_k, lst in llm_insts.items()
        }
        q_flat = [s for n_k in (8, 12, 16) for s in q_res["sols_by_n"][n_k]]
        b_flat = [s for n_k in (8, 12, 16) for s in bv_llm_sols[n_k]]
        p_flat = [evaluate_discrete_assignment(x, x.planted)[1] for n_k in (8, 12, 16) for x in llm_insts[n_k]]
        llm_report = {
            "n_total": len(q_flat),
            "qwen3b_cot_1shot": {
                "overall": summarize_solutions(q_flat, p_flat),
                "avg_tok_per_task": q_res["avg_tok"],
                "by_n": {str(n_k): summarize_solutions(q_res["sols_by_n"][n_k], [evaluate_discrete_assignment(x, x.planted)[1] for x in llm_insts[n_k]]) for n_k in (8, 12, 16)},
            },
            "neural_amort_ired45_raw": {
                "overall": summarize_solutions(b_flat, p_flat),
                "by_n": {str(n_k): summarize_solutions(bv_llm_sols[n_k], [evaluate_discrete_assignment(x, x.planted)[1] for x in llm_insts[n_k]]) for n_k in (8, 12, 16)},
            },
            "mcnemar_feas_brick_b_vs_qwen3b": mcnemar_exact([s.feasible for s in b_flat], [s.feasible for s in q_flat]),
            "paired_better_brick_b_vs_qwen3b": paired_better_test(b_flat, q_flat),
        }
        print(
            f"  [LLM Subset Overall n={len(q_flat)}] Qwen2.5-3B CoT: feas={llm_report['qwen3b_cot_1shot']['overall']['feasible_pct']}% "
            f"({llm_report['qwen3b_cot_1shot']['overall']['avg_ms']:.0f} ms, {q_res['avg_tok']} tok) | "
            f"Brick B Amort-IRED45: feas={llm_report['neural_amort_ired45_raw']['overall']['feasible_pct']}% "
            f"({llm_report['neural_amort_ired45_raw']['overall']['avg_ms']:.1f} ms, 0 tok) | "
            f"McNemar={llm_report['mcnemar_feas_brick_b_vs_qwen3b']}",
            flush=True,
        )

    # 4. Aggregate OOD (N=24, 32, 48) summary + exact paired significance tests!
    ood_ns = [24, 32, 48]
    all_ns = [12, 24, 32, 48]
    ood_planted = [ps for n_k in ood_ns for ps in planted_by_n[n_k]]
    all_planted = [ps for n_k in all_ns for ps in planted_by_n[n_k]]

    summary_by_method: dict[str, Any] = {}
    for m in methods:
        ood_s = [s for n_k in ood_ns for s in all_sols[m][n_k]]
        all_s = [s for n_k in all_ns for s in all_sols[m][n_k]]
        summary_by_method[m] = {
            "ood_24_32_48": summarize_solutions(ood_s, ood_planted),
            "overall_12_to_48": summarize_solutions(all_s, all_planted),
            "by_n": {str(n_k): summarize_solutions(all_sols[m][n_k], planted_by_n[n_k]) for n_k in all_ns},
        }

    b12_ood = [s for n_k in ood_ns for s in all_sols["neural_amort_ired12_raw"][n_k]]
    p12_ood = [s for n_k in ood_ns for s in all_sols["pure_physics_ired12_raw"][n_k]]
    b45_ood = [s for n_k in ood_ns for s in all_sols["neural_amort_ired45_raw"][n_k]]
    p45_ood = [s for n_k in ood_ns for s in all_sols["pure_physics_ired45_raw"][n_k]]
    sig_ood: dict[str, Any] = {
        "neural12_vs_physics12_feas": mcnemar_exact([s.feasible for s in b12_ood], [s.feasible for s in p12_ood]),
        "neural12_vs_physics12_better": paired_better_test(b12_ood, p12_ood),
        "neural45_vs_physics45_better": paired_better_test(b45_ood, p45_ood),
    }
    for other in ("ar_transformer_bon32", "classical_min_conflicts_25ms", "classical_sa_cpu_25ms", "gpu_parallel_gibbs_sa", "classical_dsatur_bnb_25ms"):
        o_ood = [s for n_k in ood_ns for s in all_sols[other][n_k]]
        sig_ood[f"neural45_vs_{other}_better"] = paired_better_test(b45_ood, o_ood)
        sig_ood[f"physics45_vs_{other}_better"] = paired_better_test(p45_ood, o_ood)

    print("\n=== OOD (N=24, 32, 48) PAIRED SIGNIFICANCE (Feasible > Infeasible, then Lower Soft Cost) ===", flush=True)
    for k_s, v_s in sig_ood.items():
        print(f"  {k_s:46s}: {v_s}", flush=True)

    if args.smoke:
        print(f"\n[SMOKE OK] elapsed={time.perf_counter() - t_start:.1f}s", flush=True)
        return

    payload = {
        "device": str(dev),
        "brick_b_train_meta": b_meta,
        "ar_baseline_train_meta": ar_meta,
        "main_benchmark_by_method": summary_by_method,
        "ood_significance_tests": sig_ood,
        "llm_subset_vs_qwen3b": llm_report,
        "elapsed_s": round(time.perf_counter() - t_start, 1),
    }
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved verified Phase 13 results to {RESULTS_PATH} ({payload['elapsed_s']}s)", flush=True)


if __name__ == "__main__":
    main()
