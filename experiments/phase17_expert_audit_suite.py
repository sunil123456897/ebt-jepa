"""
Phase 17 — Expert Verification & Falsification Suite (`experiments/phase17_expert_audit_suite.py`).

Independent, deterministic, honest audit covering 5 sections on the fixed `ebt_jepa` codebase:
  - 17A: Phase 13 (Brick B) industrial solvers (OR-Tools CP-SAT, SciPy HiGHS MILP),
         matched 41 ms classical baselines (DSATUR BnB, CPU SA), fixed stall-free
         GPU-Parallel Gibbs SA, and 3-seed comparison of fast-`bmm` Pure Physics IRED
         vs Brick B (`0.34M` GNN + IRED) at `T=12` and `T=45` (plus optimality gaps!).
  - 17B: Phase 15 (`RelFOL-OOD-180`) syntactic paraphrase perturbation (`RelFOL-Para-180`)
         with Z3 equivalence verification and exact per-category accuracy drop.
  - 17C: Phase 12 (Brick V) RAM savings after `_Z_fhrr` removal (`N=10K, 50K`), `compact()`,
         de-confounded Suite 2 across ALL 5 `CHAIN_SPECS` (`seeds=12345..12349`), and a
         disjoint 25-pair unseen morphological drift suite comparing `Brick 1 + V` vs
         `Exact Symbolic Datalog` vs `Exact Symbolic Datalog + NLTK PorterStemmer`
         (with exact paired McNemar p-values and negative-control OWA checks).
  - 17D: Phase 10 (`FOLIO-203`) exact `Z3` FOL theorem prover vs 2-ary VSA
         (`mode="soft_vsa"` and `mode="exact"`) on Gold FOL, saved QLoRA 3B parses,
         and 10 adversarial quantifier-swap / equality / Cyrillic / parser tests.
  - 17E: Phase 16B single-pass forward-hook verification (`max_calls == 1` on `brick1_rel`
         and `brick1_horn`), steady-state latency, routing breakdown, and honest
         `dual_minus_max_single_pp` across `FOLIO val=60`, `FOLIO-203`, `RelFOL-OOD-180`,
         `RelFOL-Para-180`, and `ProofWriter-510`.

Usage:
  python -X utf8 -u experiments/phase17_expert_audit_suite.py --smoke
  python -X utf8 -u experiments/phase17_expert_audit_suite.py --section 17A,17B,17C,17D,17E
"""

from __future__ import annotations

import argparse
import collections
import gc
import inspect
import json
import math
from pathlib import Path
import random
import re
import statistics
import sys
import time
from typing import Any

from nltk.stem import PorterStemmer
from ortools.sat.python import cp_model
import scipy.optimize as sp_opt
import scipy.sparse as sp_sparse
import torch
import torch.nn.functional as F
import z3

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "experiments") not in sys.path:
    sys.path.insert(0, str(ROOT / "experiments"))

from ebt_jepa import (
    ByteSpanVSAEncoder,
    CSPSolution,
    DualProcessThresholds,
    DualProcessVSACore,
    EditableVSAMemory,
    FHRRAtomProjector,
    IntraWordByteJL,
    NeuralEnergyCSPPlanner,
    RelationalFOLSpanEncoder,
    WeightedCSPInstance,
    WholeStoryFOLEncoder,
    decode_relational_batch_to_fol,
    evaluate_discrete_assignment,
    generate_weighted_csp,
    make_byte_jl_vec_fn,
    parse_fol_ast,
    score_relational_fol_vsa,
    solve_csp_physics_ired,
)
from ebt_jepa.relational_fol import FolBin, FolLit, FolNot, FolQuant

from phase10_relational_folio_qlora import load_clean_splits
from phase11_brick1_span_vsa_encoder import DATA_PATH as PW_DATA_PATH, split_sentences
from phase12_brick_v_editable_vsa_memory import (
    BRICK1_CKPT as P11_ZERO_CKPT,
    CHAIN_SPECS,
    DIST_PREDS,
    ExactSymbolicMemory,
    build_dynamic_world_episode,
)
from phase13_brick_b_neural_ired_csp import (
    CKPT_PATH as P13_CKPT,
    mcnemar_exact,
    paired_better_test,
    solve_csp_dsatur_bnb,
    solve_csp_sa_cpu,
    summarize_solutions,
)
from phase15_brick1_v2_relational_fol import (
    CKPT_PATH as P15_CKPT,
    build_relfol_ood_180,
    calibrate_tau_physical_region,
    decide_tfu_from_e,
    summarize_tfu,
)
from phase16_whole_story_non_ar_folio import BACKBONE_ID, CKPT_PATH as P16_CKPT

P11_MULTI_CKPT = ROOT / "results" / "phase11_multistyle.pt"
P16B_S1_CKPT = ROOT / "results" / "phase16b_system1_modernbert_energy.pt"
P10_QLORA_CACHE = ROOT / "results" / "phase10_folio_qlora_cache_3b.json"
FOLIO_SUBSET_PATH = ROOT / "results" / "folio_real_subset.json"
OUT_PATH = ROOT / "results" / "phase17_expert_audit_results.json"


def _set_global_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _mean_std(vals: list[float]) -> dict[str, float]:
    if not vals:
        return {"mean": 0.0, "std": 0.0}
    m = statistics.mean(vals)
    s = statistics.stdev(vals) if len(vals) >= 2 else 0.0
    return {"mean": round(float(m), 3), "std": round(float(s), 3)}


def _call_with_optional_seed(fn, *args, seed: int | None = None, **kwargs):
    """Passes `seed=` if the target function accepts it (supports pre/post-fix safety checks)."""
    sig = inspect.signature(fn)
    if seed is not None and "seed" in sig.parameters:
        kwargs["seed"] = seed
    return fn(*args, **kwargs)


def _load_system1_cls():
    """Prefers renamed `System1NLIClassifier`, falling back cleanly to `System1LatentEnergy`."""
    import ebt_jepa

    if hasattr(ebt_jepa, "System1NLIClassifier"):
        return ebt_jepa.System1NLIClassifier
    return ebt_jepa.System1LatentEnergy


# ======================================================================
# 17A: Phase 13 (Brick B) Industrial Solvers & Fair-Compute Showdown
# ======================================================================
def _check_rack_distance_linear(inst: WeightedCSPInstance) -> bool:
    K = inst.n_slots
    if inst.D_rack is None:
        return False
    idx = torch.arange(K, dtype=torch.float32)
    expected = (idx.unsqueeze(0) - idx.unsqueeze(1)).abs() / max(1.0, float(K - 1))
    return float((inst.D_rack.cpu().float() - expected).abs().max().item()) < 1e-6


def solve_csp_ortools_cpsat(
    inst: WeightedCSPInstance,
    *,
    time_limit_s: float = 0.041,
    num_workers: int = 1,
    seed: int = 0,
    scale: int = 100000,
    method_name: str | None = None,
) -> tuple[CSPSolution, str]:
    """
    Exact integer-scaled OR-Tools CP-SAT formulation of WeightedCSPInstance:
      - Hard conflicts: `x[u,c] + x[v,c] <= 1`
      - Forbidden slots: `x[u,c] == 0`
      - Capacities: `sum_u w_u * x[u,c] <= cap_c`
      - Linearized rack-distance objective: `A_aff[u,v] * |c_u - c_v| / (K-1)`
    Every returned assignment is verified with `evaluate_discrete_assignment`.
    """
    assert _check_rack_distance_linear(inst), "Expected linear rack distance matrix |c_u - c_v|/(K-1)"
    t0 = time.perf_counter()
    Ah, Ac, Mf, Ut, wt, capt, _ = inst.effective_tensors("cpu")
    n, k = inst.n_nodes, inst.n_slots
    Ahl, Acl, Mfl, Ul, wl, capl = Ah.tolist(), Ac.tolist(), Mf.tolist(), Ut.tolist(), wt.tolist(), capt.tolist()

    model = cp_model.CpModel()
    x: list[list[cp_model.IntVar]] = []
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

    # Bin capacities (conservative floor on RHS avoids false-feasible float rounding)
    w_int = [int(round(wl[u] * scale)) for u in range(n)]
    for c in range(k):
        cap_int = int(math.floor(capl[c] * scale + 1e-6))
        model.add(sum(w_int[u] * x[u][c] for u in range(n)) <= cap_int)

    # Linearized rack distance: slot_u = sum_c c * x[u, c]
    slots = [sum(c * x[u][c] for c in range(k)) for u in range(n)]
    obj_terms = []
    for u in range(n):
        for c in range(k):
            coeff = int(round(Ul[u][c] * scale))
            if coeff != 0:
                obj_terms.append(coeff * x[u][c])
    denom = max(1.0, float(k - 1))
    for u in range(n):
        for v in range(u + 1, n):
            a_uv = Acl[u][v]
            if a_uv > 1e-9:
                d_uv = model.new_int_var(0, k - 1, f"d_{u}_{v}")
                model.add(d_uv >= slots[u] - slots[v])
                model.add(d_uv >= slots[v] - slots[u])
                coeff = int(round((a_uv / denom) * scale))
                if coeff != 0:
                    obj_terms.append(coeff * d_uv)
    model.minimize(sum(obj_terms))

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = float(time_limit_s)
    solver.parameters.num_search_workers = int(num_workers)
    solver.parameters.random_seed = int(seed)
    status = solver.solve(model)
    status_name = solver.status_name(status)
    dt_ms = (time.perf_counter() - t0) * 1000.0

    mname = method_name or f"ortools_cpsat_{int(round(time_limit_s * 1000))}ms"
    if status in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        c_sol = [int(next(c for c in range(k) if solver.value(x[u][c]) == 1)) for u in range(n)]
    else:
        c_sol = [int(z) for z in (inst.U + inst.M_forb * 1e4).argmin(dim=-1).tolist()]
    hv, sc = evaluate_discrete_assignment(inst, c_sol)
    return CSPSolution(c_sol, hv, sc, hv <= 1e-4, dt_ms, mname, extra={"status": status_name}), status_name


def solve_csp_highs_milp(
    inst: WeightedCSPInstance,
    *,
    time_limit_s: float = 0.041,
    method_name: str | None = None,
) -> tuple[CSPSolution, str]:
    """
    Exact linearized binary MILP via `scipy.optimize.milp` (HiGHS backend).
    Uses continuous `d_e >= |slot_u - slot_v|` (exact at optimum because objective weight > 0).
    """
    assert _check_rack_distance_linear(inst), "Expected linear rack distance matrix |c_u - c_v|/(K-1)"
    t0 = time.perf_counter()
    Ah, Ac, Mf, Ut, wt, capt, _ = inst.effective_tensors("cpu")
    n, k = inst.n_nodes, inst.n_slots
    Ahl, Acl, Mfl, Ul, wl, capl = Ah.tolist(), Ac.tolist(), Mf.tolist(), Ut.tolist(), wt.tolist(), capt.tolist()

    comm_edges = [(u, v, Acl[u][v]) for u in range(n) for v in range(u + 1, n) if Acl[u][v] > 1e-9]
    n_x = n * k
    n_d = len(comm_edges)
    n_vars = n_x + n_d
    denom = max(1.0, float(k - 1))

    c_obj = [0.0] * n_vars
    lb = [0.0] * n_vars
    ub = [1.0] * n_vars
    integrality = [1] * n_x + [0] * n_d

    for u in range(n):
        for s in range(k):
            idx = u * k + s
            c_obj[idx] = Ul[u][s]
            if Mfl[u][s] > 0.5:
                ub[idx] = 0.0
    for ei, (_, _, a_uv) in enumerate(comm_edges):
        c_obj[n_x + ei] = a_uv / denom
        ub[n_x + ei] = float(k - 1)

    rows: list[int] = []
    cols: list[int] = []
    vals: list[float] = []
    b_lo: list[float] = []
    b_hi: list[float] = []
    r_idx = 0

    # Assignment: sum_s x[u, s] == 1
    for u in range(n):
        for s in range(k):
            rows.append(r_idx)
            cols.append(u * k + s)
            vals.append(1.0)
        b_lo.append(1.0)
        b_hi.append(1.0)
        r_idx += 1

    # Hard conflicts: x[u, s] + x[v, s] <= 1
    for u in range(n):
        for v in range(u + 1, n):
            if Ahl[u][v] > 0.5:
                for s in range(k):
                    rows.extend((r_idx, r_idx))
                    cols.extend((u * k + s, v * k + s))
                    vals.extend((1.0, 1.0))
                    b_lo.append(-math.inf)
                    b_hi.append(1.0)
                    r_idx += 1

    # Capacities: sum_u w_u * x[u, s] <= cap_s
    for s in range(k):
        for u in range(n):
            rows.append(r_idx)
            cols.append(u * k + s)
            vals.append(wl[u])
        b_lo.append(-math.inf)
        b_hi.append(capl[s])
        r_idx += 1

    # Distance linearization: slot_u - slot_v - d_e <= 0 and slot_v - slot_u - d_e <= 0
    for ei, (u, v, _) in enumerate(comm_edges):
        d_col = n_x + ei
        for sign in (1.0, -1.0):
            for s in range(1, k):
                rows.append(r_idx)
                cols.append(u * k + s)
                vals.append(sign * float(s))
                rows.append(r_idx)
                cols.append(v * k + s)
                vals.append(-sign * float(s))
            rows.append(r_idx)
            cols.append(d_col)
            vals.append(-1.0)
            b_lo.append(-math.inf)
            b_hi.append(0.0)
            r_idx += 1

    A_mat = sp_sparse.csc_matrix((vals, (rows, cols)), shape=(r_idx, n_vars))
    constraints = sp_opt.LinearConstraint(A_mat, b_lo, b_hi)
    bounds = sp_opt.Bounds(lb, ub)
    res = sp_opt.milp(
        c=c_obj,
        integrality=integrality,
        bounds=bounds,
        constraints=constraints,
        options={"time_limit": float(time_limit_s), "mip_rel_gap": 1e-4},
    )
    dt_ms = (time.perf_counter() - t0) * 1000.0
    mname = method_name or f"scipy_highs_milp_{int(round(time_limit_s * 1000))}ms"

    if res.x is not None:
        xv = res.x[:n_x]
        c_sol = [int(max(range(k), key=lambda s: float(xv[u * k + s]))) for u in range(n)]
        status_name = "OPTIMAL" if res.status == 0 else ("TIME_LIMIT_FEAS" if res.status == 1 else f"STATUS_{res.status}")
    else:
        c_sol = [int(z) for z in (inst.U + inst.M_forb * 1e4).argmin(dim=-1).tolist()]
        status_name = f"NO_SOL_{res.status}"

    hv, sc = evaluate_discrete_assignment(inst, c_sol)
    if status_name == "TIME_LIMIT_FEAS" and hv > 1e-4:
        status_name = "TIME_LIMIT_INFEAS_INCUMBENT"
    return CSPSolution(c_sol, hv, sc, hv <= 1e-4, dt_ms, mname, extra={"status": status_name}), status_name


@torch.no_grad()
def solve_csp_sa_gpu_parallel_fixed(
    inst: WeightedCSPInstance,
    *,
    n_replicas: int = 64,
    budget_ms: float = 41.0,
    seed: int = 0,
    device: str | torch.device = "cuda",
) -> CSPSolution:
    """
    Fixed GPU-Parallel Discrete Gibbs SA (eliminates per-node `.item()` CUDA stalls
    and replaces slow `torch.multinomial` with exact Gumbel-max categorical sampling!).
    Runs a single matched-wall-clock geometric annealing sweep (`T: 3.0 -> 0.03`) calibrated
    to `budget_ms` across `n_replicas` parallel chains on identical GPU hardware.
    """
    dev = torch.device(device)
    Ah, Ac, Mf, Ut, wt, capt, Dt = inst.effective_tensors(dev)
    if dev.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    gen = torch.Generator(device=dev)
    gen.manual_seed(int(seed))
    M, N, K = int(n_replicas), inst.n_nodes, inst.n_slots
    # Scale sweeps to N so wall-clock matches ~41-44 ms on RTX 5060 (kernel-launch bound ~0.45 ms/node)
    scale = float(budget_ms) / 41.0
    n_sweeps = max(1, int(round(scale * (41.0 / max(1.0, 0.455 * N)))))
    if budget_ms >= 35.0 and budget_ms <= 48.0:
        n_sweeps = {12: 7, 24: 4, 32: 3, 48: 2}.get(N, n_sweeps)

    c = torch.randint(0, K, (M, N), generator=gen, device=dev)
    P_oh = F.one_hot(c, num_classes=K).float()
    loads = (wt.view(1, N, 1) * P_oh).sum(dim=1)  # (M, K)

    # Pre-slice GPU scalar views to eliminate `.item()` synchronization inside the sweep loop
    wt_views = [wt[u] for u in range(N)]
    Ah_rows = [Ah[u] for u in range(N)]
    Ac_rows = [Ac[u] for u in range(N)]
    Mf_rows = [Mf[u].unsqueeze(0) for u in range(N)]
    Ut_rows = [Ut[u].unsqueeze(0) for u in range(N)]
    capt_row = capt.unsqueeze(0)

    total_steps = max(1, n_sweeps * N)
    idx_step = 0
    for _ in range(n_sweeps):
        for u in range(N):
            frac = idx_step / max(1, total_steps - 1)
            idx_step += 1
            inv_T = 1.0 / (3.0 * ((0.03 / 3.0) ** frac))
            wu = wt_views[u]
            loads_wo = loads - wu * P_oh[:, u, :]
            base_ex = F.relu(loads_wo - capt_row - 1e-5)
            add_ex = F.relu(loads_wo + wu - capt_row - 1e-5) - base_ex
            tot_cap_ex = base_ex.sum(dim=-1, keepdim=True) + add_ex

            h_u = torch.matmul(Ah_rows[u], P_oh) + Mf_rows[u] + 1.8 * tot_cap_ex
            s_u = Ut_rows[u] + torch.matmul(torch.matmul(Ac_rows[u], P_oh), Dt)
            logits = -(20.0 * h_u + s_u) * inv_T
            u_rand = torch.rand(logits.shape, generator=gen, device=dev, dtype=logits.dtype).clamp(min=1e-6, max=1.0 - 1e-6)
            gumbel = -torch.log(-torch.log(u_rand))
            new_cu = (logits + gumbel).argmax(dim=-1)
            new_oh = F.one_hot(new_cu, num_classes=K).float()
            loads = loads_wo + wu * new_oh
            c[:, u] = new_cu
            P_oh[:, u, :] = new_oh

    # Single host sync at end to select best replica
    hv_all, sc_all = _eval_batch_fast_scores(P_oh, Ah, Ac, Mf, Ut, wt, capt, Dt)
    cand_key = (hv_all > 1e-4).float() * 1e6 + hv_all * 1e4 + sc_all
    bm = int(cand_key.argmin().item())
    best_hv, best_sc = float(hv_all[bm].item()), float(sc_all[bm].item())
    best_c = [int(x) for x in c[bm].tolist()]
    if dev.type == "cuda":
        torch.cuda.synchronize()
    dt_ms = (time.perf_counter() - t0) * 1000.0
    return CSPSolution(best_c, best_hv, best_sc, best_hv <= 1e-4, dt_ms, "gpu_parallel_gibbs_sa_fixed_41ms", extra={"n_sweeps": n_sweeps})


def _eval_batch_fast_scores(P_oh, Ah, Ac, Mf, Ut, wt, capt, Dt):
    from ebt_jepa import evaluate_csp_batch_probs

    return evaluate_csp_batch_probs(P_oh, Ah, Ac, Mf, Ut, wt, capt, Dt)


def run_section_17a(dev: torch.device, *, smoke: bool = False) -> dict[str, Any]:
    print("\n" + "=" * 78, flush=True)
    print("SECTION 17A: Phase 13 (Brick B) Industrial Solvers & Fair-Compute Showdown", flush=True)
    print("=" * 78, flush=True)
    t0 = time.perf_counter()

    n_per = 4 if smoke else 50
    ns = [12, 24, 32, 48]
    ood_ns = [24, 32, 48]
    seeds = [0, 1] if smoke else [0, 1, 2]

    planner = NeuralEnergyCSPPlanner(d_hid=96, n_init_layers=4, init_scale=0.55).to(dev).eval()
    ck = torch.load(P13_CKPT, map_location=dev, weights_only=True)
    planner.load_state_dict(ck["state_dict"])

    # Warmup GPU kernels
    _w = generate_weighted_csp(24, seed=999999)
    _call_with_optional_seed(planner.solve, _w, n_replicas=64, n_steps=12, polish_passes=0, seed=0)
    _call_with_optional_seed(solve_csp_physics_ired, _w, n_replicas=64, n_steps=12, polish_passes=0, device=dev, seed=0)
    solve_csp_sa_gpu_parallel_fixed(_w, n_replicas=64, budget_ms=10.0, seed=0, device=dev)

    instances_by_n: dict[int, list[WeightedCSPInstance]] = {}
    planted_by_n: dict[int, list[float]] = {}
    for n_nodes in ns:
        insts = [
            generate_weighted_csp(
                n_nodes,
                n_slots=4,
                avg_hard_deg=4.5,
                avg_aff_deg=5.0,
                forb_prob=0.20,
                cap_slack=1.08,
                use_rack_distance=True,
                seed=900000 + 1000 * n_nodes + i,
            )
            for i in range(n_per)
        ]
        instances_by_n[n_nodes] = insts
        planted_by_n[n_nodes] = [evaluate_discrete_assignment(x, x.planted)[1] for x in insts]

    # Single-run deterministic solvers
    single_sols: dict[str, dict[int, list[CSPSolution]]] = {
        "ortools_cpsat_41ms": {},
        "ortools_cpsat_250ms": {},
        "scipy_highs_milp_41ms": {},
        "scipy_highs_milp_250ms": {},
        "dsatur_bnb_41ms": {},
    }
    solver_statuses: dict[str, dict[str, dict[str, int]]] = {
        k: {} for k in ("ortools_cpsat_41ms", "ortools_cpsat_250ms", "scipy_highs_milp_41ms", "scipy_highs_milp_250ms")
    }

    # Multi-seed solvers (seeds = 0, 1, 2)
    multi_names = [
        "cpu_sa_41ms",
        "gpu_gibbs_sa_fixed_41ms",
        "pure_physics_ired12",
        "brick_b_neural_ired12",
        "pure_physics_ired45",
        "brick_b_neural_ired45",
    ]
    multi_sols: dict[str, dict[int, dict[int, list[CSPSolution]]]] = {m: {s: {} for s in seeds} for m in multi_names}

    for n_nodes in ns:
        insts = instances_by_n[n_nodes]
        for label, lim in (("ortools_cpsat_41ms", 0.041), ("ortools_cpsat_250ms", 0.250)):
            sols, sts = [], collections.Counter()
            for i, x in enumerate(insts):
                sol, st = solve_csp_ortools_cpsat(x, time_limit_s=lim, num_workers=1, seed=0, method_name=label)
                sols.append(sol)
                sts[st] += 1
            single_sols[label][n_nodes] = sols
            solver_statuses[label][str(n_nodes)] = dict(sts)

        for label, lim in (("scipy_highs_milp_41ms", 0.041), ("scipy_highs_milp_250ms", 0.250)):
            sols, sts = [], collections.Counter()
            for x in insts:
                sol, st = solve_csp_highs_milp(x, time_limit_s=lim, method_name=label)
                sols.append(sol)
                sts[st] += 1
            single_sols[label][n_nodes] = sols
            solver_statuses[label][str(n_nodes)] = dict(sts)

        single_sols["dsatur_bnb_41ms"][n_nodes] = [solve_csp_dsatur_bnb(x, budget_ms=41.0) for x in insts]

        for s in seeds:
            multi_sols["cpu_sa_41ms"][s][n_nodes] = [solve_csp_sa_cpu(x, budget_ms=41.0, seed=s * 10000 + i) for i, x in enumerate(insts)]
            multi_sols["gpu_gibbs_sa_fixed_41ms"][s][n_nodes] = [
                solve_csp_sa_gpu_parallel_fixed(x, n_replicas=64, budget_ms=41.0, seed=s * 10000 + i, device=dev) for i, x in enumerate(insts)
            ]
            multi_sols["pure_physics_ired12"][s][n_nodes] = [
                _call_with_optional_seed(solve_csp_physics_ired, x, n_replicas=64, n_steps=12, polish_passes=0, device=dev, seed=s * 10000 + i)
                for i, x in enumerate(insts)
            ]
            multi_sols["brick_b_neural_ired12"][s][n_nodes] = [
                _call_with_optional_seed(planner.solve, x, n_replicas=64, n_steps=12, polish_passes=0, method_name="brick_b_neural_ired12", seed=s * 10000 + i)
                for i, x in enumerate(insts)
            ]
            multi_sols["pure_physics_ired45"][s][n_nodes] = [
                _call_with_optional_seed(solve_csp_physics_ired, x, n_replicas=64, n_steps=45, polish_passes=0, device=dev, seed=s * 10000 + i)
                for i, x in enumerate(insts)
            ]
            multi_sols["brick_b_neural_ired45"][s][n_nodes] = [
                _call_with_optional_seed(planner.solve, x, n_replicas=64, n_steps=45, polish_passes=0, method_name="brick_b_neural_ired45", seed=s * 10000 + i)
                for i, x in enumerate(insts)
            ]
        print(f"  [17A N={n_nodes}] done ({time.perf_counter()-t0:.1f}s)", flush=True)

    ood_planted = [ps for nk in ood_ns for ps in planted_by_n[nk]]
    all_planted = [ps for nk in ns for ps in planted_by_n[nk]]

    def _agg_single(by_n: dict[int, list[CSPSolution]]) -> dict[str, Any]:
        return {
            "ood_24_32_48": summarize_solutions([x for nk in ood_ns for x in by_n[nk]], ood_planted),
            "overall_12_to_48": summarize_solutions([x for nk in ns for x in by_n[nk]], all_planted),
            "by_n": {str(nk): summarize_solutions(by_n[nk], planted_by_n[nk]) for nk in ns},
        }

    def _agg_multi(by_seed: dict[int, dict[int, list[CSPSolution]]]) -> dict[str, Any]:
        per_seed = {str(s): _agg_single(by_seed[s]) for s in seeds}

        def _ms_block(scope_fn):
            sms = [scope_fn(per_seed[str(s)]) for s in seeds]
            softs = [x["feasible_soft_cost"] for x in sms if x["feasible_soft_cost"] is not None]
            ratios = [x["soft_ratio_vs_planted"] for x in sms if x["soft_ratio_vs_planted"] is not None]
            return {
                "feasible_pct": _mean_std([x["feasible_pct"] for x in sms]),
                "avg_hard_viol": _mean_std([x["avg_hard_viol"] for x in sms]),
                "feasible_soft_cost": _mean_std(softs) if softs else None,
                "soft_ratio_vs_planted": _mean_std(ratios) if ratios else None,
                "avg_ms": _mean_std([x["avg_ms"] for x in sms]),
            }

        return {
            "ood_24_32_48_mean_std": _ms_block(lambda d: d["ood_24_32_48"]),
            "overall_12_to_48_mean_std": _ms_block(lambda d: d["overall_12_to_48"]),
            "by_n_mean_std": {str(nk): _ms_block(lambda d, k=str(nk): d["by_n"][k]) for nk in ns},
            "per_seed": per_seed,
        }

    summary_single = {k: _agg_single(v) for k, v in single_sols.items()}
    summary_multi = {k: _agg_multi(v) for k, v in multi_sols.items()}

    # Optimality gap vs OR-Tools CP-SAT 250ms (reference best-known feasible soft cost)
    ref_gaps: dict[str, Any] = {}
    for nk in ns:
        ref_sols = single_sols["ortools_cpsat_250ms"][nk]
        opt_mask = [s.extra and s.extra.get("status") == "OPTIMAL" for s in ref_sols]
        row_info: dict[str, Any] = {"n_cpsat250_optimal": int(sum(1 for m in opt_mask if m)), "n_total": len(ref_sols)}
        for name, get_sols in [
            ("brick_b_neural_ired45_seed0", lambda k=nk: multi_sols["brick_b_neural_ired45"][seeds[0]][k]),
            ("pure_physics_ired45_seed0", lambda k=nk: multi_sols["pure_physics_ired45"][seeds[0]][k]),
            ("gpu_gibbs_sa_fixed_41ms_seed0", lambda k=nk: multi_sols["gpu_gibbs_sa_fixed_41ms"][seeds[0]][k]),
            ("ortools_cpsat_41ms", lambda k=nk: single_sols["ortools_cpsat_41ms"][k]),
            ("scipy_highs_milp_250ms", lambda k=nk: single_sols["scipy_highs_milp_250ms"][k]),
        ]:
            c_sols = get_sols()
            gaps = [
                100.0 * (cs.soft_cost - rs.soft_cost) / max(1e-6, rs.soft_cost)
                for cs, rs in zip(c_sols, ref_sols)
                if cs.feasible and rs.feasible
            ]
            row_info[f"{name}_gap_vs_cpsat250_pct"] = round(statistics.mean(gaps), 2) if gaps else None
        ref_gaps[str(nk)] = row_info

    # Paired significance on OOD (N=24, 32, 48) per seed and pooled
    sig: dict[str, Any] = {"per_seed": {}, "pooled_3seeds": {}}
    for s in seeds:
        b12 = [x for nk in ood_ns for x in multi_sols["brick_b_neural_ired12"][s][nk]]
        p12 = [x for nk in ood_ns for x in multi_sols["pure_physics_ired12"][s][nk]]
        b45 = [x for nk in ood_ns for x in multi_sols["brick_b_neural_ired45"][s][nk]]
        p45 = [x for nk in ood_ns for x in multi_sols["pure_physics_ired45"][s][nk]]
        gs = [x for nk in ood_ns for x in multi_sols["gpu_gibbs_sa_fixed_41ms"][s][nk]]
        cp41 = [x for nk in ood_ns for x in single_sols["ortools_cpsat_41ms"][nk]]
        cp250 = [x for nk in ood_ns for x in single_sols["ortools_cpsat_250ms"][nk]]
        hi41 = [x for nk in ood_ns for x in single_sols["scipy_highs_milp_41ms"][nk]]
        hi250 = [x for nk in ood_ns for x in single_sols["scipy_highs_milp_250ms"][nk]]
        csa = [x for nk in ood_ns for x in multi_sols["cpu_sa_41ms"][s][nk]]
        ds = [x for nk in ood_ns for x in single_sols["dsatur_bnb_41ms"][nk]]
        sig["per_seed"][str(s)] = {
            "neural12_vs_physics12_feas": mcnemar_exact([x.feasible for x in b12], [x.feasible for x in p12]),
            "neural12_vs_physics12_better": paired_better_test(b12, p12),
            "neural45_vs_physics45_feas": mcnemar_exact([x.feasible for x in b45], [x.feasible for x in p45]),
            "neural45_vs_physics45_better": paired_better_test(b45, p45),
            "neural45_vs_cpsat41_better": paired_better_test(b45, cp41),
            "neural45_vs_cpsat250_better": paired_better_test(b45, cp250),
            "neural45_vs_highs41_better": paired_better_test(b45, hi41),
            "neural45_vs_highs250_better": paired_better_test(b45, hi250),
            "neural45_vs_gpu_gibbs_fixed_better": paired_better_test(b45, gs),
            "neural45_vs_cpu_sa41_better": paired_better_test(b45, csa),
            "neural45_vs_dsatur41_better": paired_better_test(b45, ds),
        }

    # Pooled across 3 seeds
    b12_all = [x for s in seeds for nk in ood_ns for x in multi_sols["brick_b_neural_ired12"][s][nk]]
    p12_all = [x for s in seeds for nk in ood_ns for x in multi_sols["pure_physics_ired12"][s][nk]]
    b45_all = [x for s in seeds for nk in ood_ns for x in multi_sols["brick_b_neural_ired45"][s][nk]]
    p45_all = [x for s in seeds for nk in ood_ns for x in multi_sols["pure_physics_ired45"][s][nk]]
    sig["pooled_3seeds"] = {
        "neural12_vs_physics12_feas": mcnemar_exact([x.feasible for x in b12_all], [x.feasible for x in p12_all]),
        "neural12_vs_physics12_better": paired_better_test(b12_all, p12_all),
        "neural45_vs_physics45_feas": mcnemar_exact([x.feasible for x in b45_all], [x.feasible for x in p45_all]),
        "neural45_vs_physics45_better": paired_better_test(b45_all, p45_all),
    }

    print("\n--- 17A OOD (N=24,32,48) Summary ---", flush=True)
    for k, v in summary_single.items():
        o = v["ood_24_32_48"]
        print(f"  {k:28s}: feas={o['feasible_pct']:5.1f}% | soft={o['feasible_soft_cost']} (ratio={o['soft_ratio_vs_planted']}) | {o['avg_ms']:5.1f} ms", flush=True)
    for k, v in summary_multi.items():
        o = v["ood_24_32_48_mean_std"]
        sc_str = f"{o['feasible_soft_cost']['mean']:.2f}±{o['feasible_soft_cost']['std']:.2f}" if o["feasible_soft_cost"] else "None"
        print(f"  {k:28s}: feas={o['feasible_pct']['mean']:5.1f}±{o['feasible_pct']['std']:.1f}% | soft={sc_str} | {o['avg_ms']['mean']:5.1f}±{o['avg_ms']['std']:.1f} ms", flush=True)
    print(f"  BrickB45 vs Phys45 (pooled OOD): {sig['pooled_3seeds']['neural45_vs_physics45_better']}", flush=True)
    print(f"  BrickB12 vs Phys12 (pooled OOD): {sig['pooled_3seeds']['neural12_vs_physics12_better']}", flush=True)

    return {
        "seeds": seeds,
        "n_per_size": n_per,
        "sizes": ns,
        "single_run_solvers": summary_single,
        "multi_seed_solvers": summary_multi,
        "solver_statuses": solver_statuses,
        "optimality_gap_vs_cpsat250": ref_gaps,
        "ood_significance": sig,
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }


# ======================================================================
# 17B: Phase 15 (`RelFOL-OOD-180`) Syntactic Paraphrase Perturbation
# ======================================================================
_VERB_PP = {
    "calibrates": "calibrated",
    "transmits": "transmitted",
    "intercepts": "intercepted",
    "protects": "protected",
    "observes": "observed",
    "activates": "activated",
}


def build_relfol_para_180(n_per_cat: int = 30) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """
    Exact 1-to-1 syntactic paraphrase of `build_relfol_ood_180` using the same RNG draws,
    entities, predicates, objects, and gold labels, rewritten in unseen English syntax:
    passive voice, `Whenever...`, `Not a single...`, `It is either the case that ... or ...`,
    and `There exists a ... that ...`. Also returns canonical FOL triples for Z3 verification.
    """
    rng = random.Random(15015)
    items: list[dict[str, Any]] = []
    fol_specs: list[dict[str, Any]] = []

    ent_pref = ["Xylar", "Krypt", "Nyxen", "Vortx", "Qazim", "Thorn", "Zynk", "Brav", "Ceph", "Onyx"]
    pred_roots = ["kren", "vost", "drel", "falm", "grix", "pelm", "snor", "tuv", "wex", "yond"]
    verbs = [
        ("calibrates", "calibrate"),
        ("transmits", "transmit"),
        ("intercepts", "intercept"),
        ("protects", "protect"),
        ("observes", "observe"),
        ("activates", "activate"),
    ]

    def mk_ent(i):
        return f"{ent_pref[i % len(ent_pref)]}-{rng.randrange(10, 99)}"

    def mk_pred(i):
        return f"{pred_roots[i % len(pred_roots)]}{rng.choice(['ic', 'al', 'ous'])}"

    def mk_obj(i):
        return f"the {pred_roots[(i + 3) % len(pred_roots)]}ic vault-{rng.randrange(1, 9)}"

    def _sym(s: str) -> str:
        return re.sub(r"[^A-Za-z0-9_]", "_", s.lower())

    cats = ["Binary_RoleSwap", "Universal_2ary_Chain", "XOR_Disjunction_Refute", "Existential_Witness", "MultiQuant_AllXY", "Negated_Universal_No"]
    for cat in cats:
        for k in range(int(n_per_cat)):
            gold = ["True", "False", "Unknown"][k % 3]
            a, b, c = mk_ent(k), mk_ent(k + 3), mk_ent(k + 6)
            p1, p2, p3 = mk_pred(k), mk_pred(k + 2), mk_pred(k + 5)
            o1, o2 = mk_obj(k), mk_obj(k + 4)
            v1s, v1b = verbs[k % len(verbs)]
            v2s, v2b = verbs[(k + 2) % len(verbs)]
            v1pp, v2pp = _VERB_PP[v1s], _VERB_PP[v2s]
            sa, sb, sp1, sp2, sp3, so1, so2, sv1, sv2 = map(_sym, (a, b, p1, p2, p3, o1, o2, v1b, v2b))

            if cat == "Binary_RoleSwap":
                prems = [
                    f"{b} is {v1pp} by {a}.",
                    f"{b} is characterized as {p1}.",
                    f"Whenever {b} is {v1pp} by {a}, it holds that {b} is {p2}.",
                ]
                f_prems = [f"{sv1}({sa}, {sb})", f"{sp1}({sb})", f"{sv1}({sa}, {sb}) → {sp2}({sb})"]
                if gold == "True":
                    q, fq = f"It is the case that {b} is {p2}.", f"{sp2}({sb})"
                elif gold == "False":
                    q, fq = f"It is not the case that {b} is {p2}.", f"¬{sp2}({sb})"
                else:
                    q, fq = f"{a} is {v1pp} by {b}.", f"{sv1}({sb}, {sa})"

            elif cat == "Universal_2ary_Chain":
                prems = [
                    f"{a} is characterized as {p1}, and {o1} is {v1pp} by {a}.",
                    f"Whenever someone is {p1} and {o1} is {v1pp} by them, {o2} is {v2pp} by them.",
                    f"Whenever {o2} is {v2pp} by an entity, that entity is {p2}.",
                ]
                f_prems = [
                    f"{sp1}({sa}) ∧ {sv1}({sa}, {so1})",
                    f"∀x ({sp1}(x) ∧ {sv1}(x, {so1}) → {sv2}(x, {so2}))",
                    f"∀x ({sv2}(x, {so2}) → {sp2}(x))",
                ]
                if gold == "True":
                    q, fq = f"It is the case that {a} is {p2}.", f"{sp2}({sa})"
                elif gold == "False":
                    q, fq = f"It is not the case that {a} is {p2}.", f"¬{sp2}({sa})"
                else:
                    q, fq = f"It is the case that {a} is {p3}.", f"{sp3}({sa})"

            elif cat == "XOR_Disjunction_Refute":
                prems = [
                    f"Whenever {o1} is {v1pp} by someone, it is either the case that they are {p1} or that they are {p2}, but not both.",
                    f"{o1} is {v1pp} by {a}.",
                    f"It is not the case that {a} is {p1}." if gold != "Unknown" else f"{b} is characterized as {p1}.",
                ]
                f_prems = [
                    f"∀x ({sv1}(x, {so1}) → ({sp1}(x) ⊕ {sp2}(x)))",
                    f"{sv1}({sa}, {so1})",
                    f"¬{sp1}({sa})" if gold != "Unknown" else f"{sp1}({sb})",
                ]
                if gold == "True":
                    q, fq = f"It is the case that {a} is {p2}.", f"{sp2}({sa})"
                elif gold == "False":
                    q, fq = f"It is not the case that {a} is {p2}.", f"¬{sp2}({sa})"
                else:
                    q, fq = f"It is the case that {a} is {p2}.", f"{sp2}({sa})"

            elif cat == "Existential_Witness":
                prems = [
                    f"{a} is characterized as {p1}, and {o1} is {v1pp} by {a}.",
                    f"Whenever {o1} is {v1pp} by someone, that individual is {p2}.",
                    f"Not a single {p2} is {p3}.",
                ]
                f_prems = [
                    f"{sp1}({sa}) ∧ {sv1}({sa}, {so1})",
                    f"∀x ({sv1}(x, {so1}) → {sp2}(x))",
                    f"∀x ({sp2}(x) → ¬{sp3}(x))",
                ]
                if gold == "True":
                    q, fq = f"There exists a {p2} that is someone by whom {o1} is {v1pp}.", f"∃x ({sv1}(x, {so1}) ∧ {sp2}(x))"
                elif gold == "False":
                    q, fq = f"There exists a {p2} that is {p3}.", f"∃x ({sp2}(x) ∧ {sp3}(x))"
                else:
                    q, fq = f"There exists a {p1} that is someone by whom {o2} is {v2pp}.", f"∃x ({sv2}(x, {so2}) ∧ {sp1}(x))"

            elif cat == "MultiQuant_AllXY":
                prems = [
                    f"{a} is characterized as {p1}.",
                    f"{b} is {v1pp} by {a}.",
                    f"Whenever someone is {v1pp} by a {p1}, they are {p2}.",
                ]
                f_prems = [
                    f"{sp1}({sa})",
                    f"{sv1}({sa}, {sb})",
                    f"∀x ∀y ({sp1}(x) ∧ {sv1}(x, y) → {sp2}(y))",
                ]
                if gold == "True":
                    q, fq = f"It is the case that {b} is {p2}.", f"{sp2}({sb})"
                elif gold == "False":
                    q, fq = f"It is not the case that {b} is {p2}.", f"¬{sp2}({sb})"
                else:
                    q, fq = f"It is the case that {a} is {p2}.", f"{sp2}({sa})"

            else:  # Negated_Universal_No
                prems = [
                    f"{a} is characterized as {p1}, and {o1} is {v1pp} by {a}.",
                    f"Not a single {p1} by whom {o1} is {v1pp} can {v2b} {o2}.",
                    f"Whenever {o2} is {v2pp} by someone, that individual is {p2}.",
                ]
                f_prems = [
                    f"{sp1}({sa}) ∧ {sv1}({sa}, {so1})",
                    f"∀x ({sp1}(x) ∧ {sv1}(x, {so1}) → ¬{sv2}(x, {so2}))",
                    f"∀x ({sv2}(x, {so2}) → {sp2}(x))",
                ]
                if gold == "True":
                    q, fq = f"It is not the case that {o2} is {v2pp} by {a}.", f"¬{sv2}({sa}, {so2})"
                elif gold == "False":
                    q, fq = f"{o2} is {v2pp} by {a}.", f"{sv2}({sa}, {so2})"
                else:
                    q, fq = f"It is the case that {a} is {p2}.", f"{sp2}({sa})"

            items.append({"category": cat, "premises": prems, "question": q, "gold": gold})
            fol_specs.append({"category": cat, "premises_fol": f_prems, "conclusion_fol": fq, "gold": gold})
    return items, fol_specs


def run_section_17b(dev: torch.device, *, smoke: bool = False) -> dict[str, Any]:
    print("\n" + "=" * 78, flush=True)
    print("SECTION 17B: Phase 15 RelFOL-OOD-180 vs RelFOL-Para-180 Paraphrase Stress", flush=True)
    print("=" * 78, flush=True)
    t0 = time.perf_counter()

    n_per = 6 if smoke else 30
    ood_items = build_relfol_ood_180(n_per_cat=n_per)
    para_items, para_fol_specs = build_relfol_para_180(n_per_cat=n_per)

    # Verify logical equivalence of all canonical FOL templates in Z3!
    z3_checks_ok = 0
    z3_failures = []
    for idx, sp in enumerate(para_fol_specs):
        verdict, _ = solve_fol_z3(sp["premises_fol"], sp["conclusion_fol"], timeout_ms=500)
        if verdict == sp["gold"]:
            z3_checks_ok += 1
        else:
            z3_failures.append({"idx": idx, "cat": sp["category"], "gold": sp["gold"], "z3": verdict})

    enc = RelationalFOLSpanEncoder().to(dev).eval()
    ck = torch.load(P15_CKPT, map_location=dev, weights_only=True)
    enc.load_state_dict(ck["state_dict"])
    jl = IntraWordByteJL(d_out=128, seed=2026).to(dev).eval()
    fhrr_jl = FHRRAtomProjector(d_emb=128, d_freq=128, seed=7070).to(dev).eval()
    vec_jl = make_byte_jl_vec_fn(jl, device=dev)

    def _eval_items(items: list[dict[str, Any]]):
        recs = []
        sample_fails: dict[str, dict[str, Any]] = {}
        for it in items:
            ts = time.perf_counter()
            fols = decode_relational_batch_to_fol(enc, it["premises"] + [it["question"]], device=dev)
            et, ef, _ = score_relational_fol_vsa(
                fols[:-1], fols[-1], fhrr_jl, vec_jl, cos_threshold=0.88, contra_cos_threshold=0.88
            )
            dt_ms = (time.perf_counter() - ts) * 1000.0
            pred = decide_tfu_from_e(et, ef, tau=-8.725)
            ok = pred == it["gold"]
            recs.append({"category": it["category"], "gold": it["gold"], "pred": pred, "ok": ok, "ms": dt_ms, "tok": 0.0})
            if not ok and it["category"] not in sample_fails:
                sample_fails[it["category"]] = {
                    "premises": it["premises"],
                    "question": it["question"],
                    "gold": it["gold"],
                    "pred": pred,
                    "decoded_premises_fol": fols[:-1],
                    "decoded_question_fol": fols[-1],
                }
        return recs, summarize_tfu(recs), sample_fails

    ood_recs, sm_ood, _ = _eval_items(ood_items)
    para_recs, sm_para, para_fails = _eval_items(para_items)

    drop_by_cat = {
        cat: round(sm_ood["by_category"][cat] - sm_para["by_category"][cat], 1)
        for cat in sorted(sm_ood["by_category"])
    }
    mcn = mcnemar_exact([r["ok"] for r in ood_recs], [r["ok"] for r in para_recs])

    print(f"  Z3 Gold-Template Soundness Check: {z3_checks_ok}/{len(para_fol_specs)} exact match", flush=True)
    print(f"  RelFOL-OOD-{len(ood_items)} : {sm_ood['overall_pct']:5.1f}% | cats={sm_ood['by_category']}", flush=True)
    print(f"  RelFOL-Para-{len(para_items)}: {sm_para['overall_pct']:5.1f}% | cats={sm_para['by_category']}", flush=True)
    print(f"  Drop (pp)       : {round(sm_ood['overall_pct'] - sm_para['overall_pct'], 1):+.1f} pp | by_cat={drop_by_cat} | McNemar={mcn}", flush=True)

    return {
        "n_items": len(ood_items),
        "z3_gold_template_verified": f"{z3_checks_ok}/{len(para_fol_specs)}",
        "z3_gold_template_failures": z3_failures[:5],
        "relfol_ood": sm_ood,
        "relfol_para": sm_para,
        "overall_drop_pp": round(sm_ood["overall_pct"] - sm_para["overall_pct"], 1),
        "drop_by_category_pp": drop_by_cat,
        "mcnemar_ood_vs_para": mcn,
        "sample_failure_traces_by_cat": para_fails,
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }


# ======================================================================
# 17C: Phase 12 (Brick V) De-confounded Suite 2, RAM Savings & PorterStemmer
# ======================================================================
class PorterSymbolicMemory(ExactSymbolicMemory):
    """Exact Symbolic Datalog enhanced ONLY with stdlib/NLTK `PorterStemmer` (zero weights, zero downloads)."""

    def __init__(self) -> None:
        super().__init__()
        self._stemmer = PorterStemmer()

    def _stem_pred(self, p: str) -> str:
        toks = re.findall(r"[A-Za-z0-9]+", p.strip().lower())
        return " ".join(self._stemmer.stem(t) for t in toks)

    def upsert_fact(self, s: str, p: str, pol: int) -> None:
        super().upsert_fact(s, self._stem_pred(p), pol)

    def delete_fact(self, s: str, p: str) -> None:
        self.facts.pop((s.strip().lower(), self._stem_pred(p)), None)

    def insert_rule(self, prems: list[tuple[str, str, int]], concl: tuple[str, str, int]) -> int:
        sp = [(s, self._stem_pred(p), po) for s, p, po in prems]
        cs, cp, cpo = concl
        return super().insert_rule(sp, (cs, self._stem_pred(cp), cpo))

    def query(self, subj: str, pred: str, pol: int = 0) -> str:
        return super().query(subj, self._stem_pred(pred), pol)


# 25 unique morphological drift pairs — strictly disjoint from `CHAIN_SPECS`!
UNSEEN_MORPH_25: list[tuple[str, str, str]] = [
    # (p_base, p_drift, p_unrelated_neg_ctrl)
    ("is walking quickly", "is walk quickly", "is crimson"),
    ("is heating rapidly", "is heat rapidly", "is violet"),
    ("is cooling slowly", "is cool slowly", "is ochre"),
    ("is spinning briskly", "is spin briskly", "is indigo"),
    ("is dripping steadily", "is drip steadily", "is scarlet"),
    ("is freezing solid", "is freeze solid", "is magenta"),
    ("is melting evenly", "is melt evenly", "is teal"),
    ("is blinking softly", "is blink softly", "is maroon"),
    ("is pulsing sharply", "is pulse sharply", "is olive"),
    ("is flowing smoothly", "is flow smoothly", "is azure"),
    ("is cracking cleanly", "is crack cleanly", "is turquoise"),
    ("is boiling fiercely", "is boil fiercely", "is chartreuse"),
    ("is bending slightly", "is bend slightly", "is vermilion"),
    ("is burning dimly", "is burn dimly", "is lavender"),
    ("is shifting abruptly", "is shift abruptly", "is beige"),
    ("is clicking lightly", "is click lightly", "is coral"),
    ("is flickering faintly", "is flicker faintly", "is cyan"),
    ("is sinking gradually", "is sink gradually", "is lilac"),
    ("is floating gently", "is float gently", "is plum"),
    ("is swelling visibly", "is swell visibly", "is pewter"),
    ("is fading swiftly", "is fade swiftly", "is sepia"),
    ("is rotating steadily", "is rotate steadily", "is auburn"),
    ("is charging slowly", "is charge slowly", "is ochreous"),
    ("is leaking quietly", "is leak quietly", "is sable"),
    ("is rusting slowly", "is rust slowly", "is umber"),
]


def run_section_17c(dev: torch.device, *, smoke: bool = False) -> dict[str, Any]:
    print("\n" + "=" * 78, flush=True)
    print("SECTION 17C: Phase 12 (Brick V) RAM, De-confounded 5-Spec & PorterStemmer", flush=True)
    print("=" * 78, flush=True)
    t0 = time.perf_counter()

    # 1. RAM footprint at N=10,000 and N=50,000 (confirming ~50% savings after `_Z_fhrr` removal)
    ram_results: dict[str, Any] = {}
    for n_f, old_mb in ((10_000, 20.6), (50_000, 99.1)):
        mem = EditableVSAMemory(d_emb=128, d_freq=128, device=dev)
        subjs = [f"node-{i:05d}" for i in range(n_f)]
        preds = [DIST_PREDS[i % len(DIST_PREDS)] for i in range(n_f)]
        pols = torch.zeros(n_f, dtype=torch.long, device=dev)
        es = torch.cat([mem.jl.encode_strings(subjs[ci : ci + 10_000], dev) for ci in range(0, n_f, 10_000)], dim=0)
        ep = torch.cat([mem.jl.encode_strings(preds[ci : ci + 10_000], dev) for ci in range(0, n_f, 10_000)], dim=0)
        mem.batch_insert_facts_vec(es, ep, pols, revise=False)
        mb = round(mem.memory_bytes() / (1024.0 * 1024.0), 2)
        has_z_fhrr = hasattr(mem, "_Z_fhrr")
        entry: dict[str, Any] = {
            "n_active_facts": mem.n_active_facts,
            "memory_mb": mb,
            "historical_mb_with_z_fhrr": old_mb,
            "savings_pct": round(100.0 * (old_mb - mb) / old_mb, 1),
            "bytes_per_active_fact": round(mem.memory_bytes() / max(1, mem.n_active_facts), 1),
            "has_dead_z_fhrr_attr": has_z_fhrr,
        }
        if n_f == 10_000 and hasattr(mem, "compact"):
            for i in range(0, 5000):
                mem._active[i] = False
            before_compact_mb = round(mem.memory_bytes() / (1024.0 * 1024.0), 2)
            removed = mem.compact()
            after_compact_mb = round(mem.memory_bytes() / (1024.0 * 1024.0), 2)
            entry["compact_test"] = {
                "removed_tombstones": int(removed),
                "active_after": mem.n_active_facts,
                "before_mb": before_compact_mb,
                "after_mb": after_compact_mb,
            }
        ram_results[str(n_f)] = entry
        print(f"  [RAM N={n_f:,}] {mb:.2f} MB (was {old_mb:.1f} MB -> {entry['savings_pct']:.1f}% savings, _Z_fhrr={has_z_fhrr})", flush=True)
        del mem, es, ep
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    # Load Brick 1 checkpoint used in Phase 12
    ck11 = torch.load(P11_ZERO_CKPT, map_location=dev, weights_only=True)
    enc = ByteSpanVSAEncoder().to(dev).eval()
    enc.load_state_dict(ck11["state_dict"] if "state_dict" in ck11 else ck11)

    # 2. De-confounded Suite 2 across ALL 5 CHAIN_SPECS (seeds 12345..12349)
    n_txt = 500 if smoke else 10_000
    suite_seeds = [12345, 12346, 12347, 12348, 12349]
    s2_by_sys: dict[str, list[dict[str, Any]]] = {
        "brick1_plus_v": [],
        "exact_symbolic": [],
        "exact_symbolic_porter": [],
    }
    s2_per_seed: list[dict[str, Any]] = []
    for sd in suite_seeds:
        spec_idx = sd % len(CHAIN_SPECS)
        ep = build_dynamic_world_episode(n_txt, seed=sd, n_extra_rule_chains=0)
        mem = EditableVSAMemory(d_emb=128, d_freq=128, device=dev)
        init_texts = [t for _, _, _, t in ep["init_facts"]] + [t for _, _, t in ep["rules"]]
        ti0 = time.perf_counter()
        mem.ingest_texts(init_texts, enc, batch_size=512, revise=False)
        for ed in ep["edits"]:
            if ed["op"] == "upsert_fact":
                mem.ingest_texts([ed["text"]], enc, revise=True)
            elif ed["op"] in ("delete_fact", "retract_rule"):
                mem.retract_text(ed["text"], enc)
        if dev.type == "cuda":
            torch.cuda.synchronize()
        ing_s = round(time.perf_counter() - ti0, 2)

        sym_e = ExactSymbolicMemory()
        sym_p = PorterSymbolicMemory()
        for sm in (sym_e, sym_p):
            for s, p, po, _ in ep["init_facts"]:
                sm.upsert_fact(s, p, po)
            rids = [sm.insert_rule(pr, co) for pr, co, _ in ep["rules"]]
            for ed in ep["edits"]:
                if ed["op"] == "upsert_fact":
                    sm.upsert_fact(ed["subj"], ed["pred"], ed["pol"])
                elif ed["op"] == "delete_fact":
                    sm.delete_fact(ed["subj"], ed["pred"])
                elif ed["op"] == "retract_rule":
                    sm.retract_rule(rids[ed["rule_idx"]])

        seed_ok = {"brick1_plus_v": 0, "exact_symbolic": 0, "exact_symbolic_porter": 0}
        seed_morph = {}
        for q in ep["queries"]:
            r_v = mem.query_text(q["text"], enc)
            r_e = sym_e.query(q["subj"], q["pred"], q["pol"])
            r_p = sym_p.query(q["subj"], q["pred"], q["pol"])
            for sys_k, pred in (("brick1_plus_v", r_v.verdict), ("exact_symbolic", r_e), ("exact_symbolic_porter", r_p)):
                ok = pred == q["gold"]
                seed_ok[sys_k] += int(ok)
                s2_by_sys[sys_k].append({"seed": sd, "spec_idx": spec_idx, "category": q["category"], "gold": q["gold"], "pred": pred, "ok": ok})
                if q["category"] == "Morph_Drift_Query":
                    seed_morph[sys_k] = ok
        s2_per_seed.append({
            "seed": sd,
            "chain_spec_idx": spec_idx,
            "morph_pair": [CHAIN_SPECS[spec_idx][3], CHAIN_SPECS[spec_idx][4]],
            "ingest_s": ing_s,
            "acc_pct": {k: round(100.0 * v / len(ep["queries"]), 1) for k, v in seed_ok.items()},
            "morph_ok": seed_morph,
        })
        del mem
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    def _sum_s2(recs: list[dict[str, Any]]) -> dict[str, Any]:
        cats: dict[str, list[bool]] = {}
        for r in recs:
            cats.setdefault(r["category"], []).append(r["ok"])
        return {
            "n": len(recs),
            "overall_pct": round(100.0 * sum(r["ok"] for r in recs) / max(1, len(recs)), 1),
            "by_category": {k: round(100.0 * sum(v) / len(v), 1) for k, v in sorted(cats.items())},
        }

    s2_summary = {k: _sum_s2(v) for k, v in s2_by_sys.items()}
    print(f"  [De-confounded Suite 2 N={n_txt:,}, 5 CHAIN_SPECS]:", flush=True)
    for k, v in s2_summary.items():
        print(f"    {k:24s}: {v['overall_pct']:5.1f}% | Morph={v['by_category'].get('Morph_Drift_Query', 0):5.1f}%", flush=True)

    # 3. Disjoint 25-pair unseen morphological drift suite (zero pseudo-replication!)
    # Verify disjointness from CHAIN_SPECS tokens
    chain_tokens = {w for sp in CHAIN_SPECS for phrase in sp for w in phrase.lower().split() if w != "is"}
    for pb, pd, pu in UNSEEN_MORPH_25:
        for ph in (pb, pd):
            toks = set(ph.lower().split()) - {"is"}
            assert not (toks & chain_tokens), f"Overlap with CHAIN_SPECS in {pb}/{pd}: {toks & chain_tokens}"

    m25_recs: dict[str, list[dict[str, Any]]] = {"brick1_plus_v": [], "exact_symbolic": [], "exact_symbolic_porter": []}
    m25_neg_recs: dict[str, list[bool]] = {"brick1_plus_v": [], "exact_symbolic": [], "exact_symbolic_porter": []}
    m25_details: list[dict[str, Any]] = []

    for i, (p_base, p_drift, p_unrel) in enumerate(UNSEEN_MORPH_25):
        ent = f"Unit-{i:03d}"
        p_a = f"is mat{i:02d}a"
        p_b = f"is mat{i:02d}b"
        init_facts = [(ent, p_a, 0, f"{ent} {p_a}.")]
        for d_i in range(20):
            init_facts.append((f"Dist-{d_i:03d}", DIST_PREDS[d_i % len(DIST_PREDS)], 0, f"Dist-{d_i:03d} {DIST_PREDS[d_i % len(DIST_PREDS)]}."))
        rules = [
            ([("X", p_a, 0)], ("X", p_b, 0), f"If something {p_a} then it {p_b}."),
            ([("X", p_b, 0)], ("X", p_base, 0), f"If something {p_b} then it {p_base}."),
        ]

        mem = EditableVSAMemory(d_emb=128, d_freq=128, device=dev)
        mem.ingest_texts([t for _, _, _, t in init_facts] + [t for _, _, t in rules], enc, batch_size=64, revise=False)
        rv_pos = mem.query_text(f"{ent} {p_drift}.", enc).verdict
        rv_neg = mem.query_text(f"{ent} {p_unrel}.", enc).verdict

        sym_e = ExactSymbolicMemory()
        sym_p = PorterSymbolicMemory()
        for sm in (sym_e, sym_p):
            for s, p, po, _ in init_facts:
                sm.upsert_fact(s, p, po)
            for pr, co, _ in rules:
                sm.insert_rule(pr, co)
        re_pos, re_neg = sym_e.query(ent, p_drift, 0), sym_e.query(ent, p_unrel, 0)
        rp_pos, rp_neg = sym_p.query(ent, p_drift, 0), sym_p.query(ent, p_unrel, 0)

        for k, vp, vn in (
            ("brick1_plus_v", rv_pos, rv_neg),
            ("exact_symbolic", re_pos, re_neg),
            ("exact_symbolic_porter", rp_pos, rp_neg),
        ):
            m25_recs[k].append({"pair": [p_base, p_drift], "pred": vp, "ok": vp == "True"})
            m25_neg_recs[k].append(vn == "Unknown")
        m25_details.append({
            "pair": [p_base, p_drift],
            "brick1_plus_v": rv_pos,
            "exact_symbolic": re_pos,
            "exact_symbolic_porter": rp_pos,
            "neg_ctrl_gold_unknown": {"brick1_plus_v": rv_neg, "exact_symbolic": re_neg, "exact_symbolic_porter": rp_neg},
        })

    m25_mcn = {
        "brick1_v_vs_exact": mcnemar_exact([r["ok"] for r in m25_recs["brick1_plus_v"]], [r["ok"] for r in m25_recs["exact_symbolic"]]),
        "brick1_v_vs_porter": mcnemar_exact([r["ok"] for r in m25_recs["brick1_plus_v"]], [r["ok"] for r in m25_recs["exact_symbolic_porter"]]),
        "porter_vs_exact": mcnemar_exact([r["ok"] for r in m25_recs["exact_symbolic_porter"]], [r["ok"] for r in m25_recs["exact_symbolic"]]),
    }
    m25_summary = {
        k: {
            "drift_n": len(v),
            "drift_ok": sum(r["ok"] for r in v),
            "drift_pct": round(100.0 * sum(r["ok"] for r in v) / len(v), 1),
            "neg_ctrl_unknown_pct": round(100.0 * sum(m25_neg_recs[k]) / len(m25_neg_recs[k]), 1),
        }
        for k, v in m25_recs.items()
    }
    print("  [Unseen 25-Pair Morphological Drift (unique n=25, zero pseudo-rep)]:", flush=True)
    for k, v in m25_summary.items():
        print(f"    {k:24s}: drift={v['drift_ok']:2d}/25 ({v['drift_pct']:5.1f}%) | neg_ctrl_Unk={v['neg_ctrl_unknown_pct']:5.1f}%", flush=True)
    print(f"    McNemar: {m25_mcn}", flush=True)

    return {
        "ram_savings": ram_results,
        "deconfounded_suite2": {
            "n_facts": n_txt,
            "seeds": suite_seeds,
            "summary": s2_summary,
            "per_seed": s2_per_seed,
        },
        "unseen_morph_25_pairs": {
            "summary": m25_summary,
            "mcnemar": m25_mcn,
            "details": m25_details,
        },
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }


# ======================================================================
# 17D: Phase 10 (`FOLIO-203`) Exact Z3 Theorem Prover vs 2-ary VSA
# ======================================================================
def _collect_pred_sigs(node: Any, out: dict[tuple[str, int], None]) -> None:
    if isinstance(node, FolLit):
        if node.pred != "__eq__":
            out[(node.pred, len(node.args))] = None
    elif isinstance(node, FolNot):
        _collect_pred_sigs(node.child, out)
    elif isinstance(node, FolBin):
        _collect_pred_sigs(node.left, out)
        _collect_pred_sigs(node.right, out)
    elif isinstance(node, FolQuant):
        _collect_pred_sigs(node.body, out)


def _collect_free_consts(node: Any, bound: set[str], out: set[str]) -> None:
    if isinstance(node, FolLit):
        for a in node.args:
            if a not in bound:
                out.add(a)
    elif isinstance(node, FolNot):
        _collect_free_consts(node.child, bound, out)
    elif isinstance(node, FolBin):
        _collect_free_consts(node.left, bound, out)
        _collect_free_consts(node.right, bound, out)
    elif isinstance(node, FolQuant):
        _collect_free_consts(node.body, bound | {node.var.lower()}, out)


def solve_fol_z3(
    premise_formulas: list[str],
    conclusion_formula: str,
    *,
    timeout_ms: int = 500,
) -> tuple[str, dict[str, Any]]:
    """
    Exact FOL-AST -> Z3 theorem prover using `parse_fol_ast` from `ebt_jepa.relational_fol`.
    Checks consistency guard `T == unsat` first, then `T & Not(C) == unsat` (`True`) and
    `T & C == unsat` (`False`), respecting `timeout_ms` per solver call.
    """
    t0 = time.perf_counter()
    c_ast = parse_fol_ast(conclusion_formula)
    if c_ast is None:
        return "Unknown", {"parse_ok": False, "base_inconsistent": False, "ms": round((time.perf_counter() - t0) * 1000.0, 3)}

    p_asts = []
    n_skipped = 0
    for pf in premise_formulas:
        a = parse_fol_ast(pf)
        if a is None:
            n_skipped += 1
        else:
            p_asts.append(a)

    E = z3.DeclareSort("E")
    sigs: dict[tuple[str, int], None] = {}
    consts_set: set[str] = set()
    for a in p_asts + [c_ast]:
        _collect_pred_sigs(a, sigs)
        _collect_free_consts(a, set(), consts_set)

    pred_syms: dict[tuple[str, int], Any] = {}
    for pname, arity in sigs:
        if arity == 0:
            pred_syms[(pname, 0)] = z3.Bool(f"p__{pname}")
        else:
            pred_syms[(pname, arity)] = z3.Function(f"p__{pname}__{arity}", *([E] * arity), z3.BoolSort())
    const_syms: dict[str, Any] = {c: z3.Const(f"c__{c}", E) for c in sorted(consts_set)}
    q_depth = [0]

    def _to_z3(node: Any, env: dict[str, Any]):
        if isinstance(node, FolLit):
            if node.pred == "__eq__" and len(node.args) == 2:
                lhs = env[node.args[0]] if node.args[0] in env else const_syms[node.args[0]]
                rhs = env[node.args[1]] if node.args[1] in env else const_syms[node.args[1]]
                expr = lhs == rhs
            else:
                ar = len(node.args)
                if ar == 0:
                    expr = pred_syms[(node.pred, 0)]
                else:
                    args_z = [env[a] if a in env else const_syms[a] for a in node.args]
                    expr = pred_syms[(node.pred, ar)](*args_z)
            return z3.Not(expr) if node.pol == 1 else expr
        if isinstance(node, FolNot):
            return z3.Not(_to_z3(node.child, env))
        if isinstance(node, FolBin):
            l_z = _to_z3(node.left, env)
            r_z = _to_z3(node.right, env)
            if node.op == "AND":
                return z3.And(l_z, r_z)
            if node.op == "OR":
                return z3.Or(l_z, r_z)
            if node.op == "IMP":
                return z3.Implies(l_z, r_z)
            if node.op == "IFF":
                return l_z == r_z
            if node.op == "XOR":
                return z3.Xor(l_z, r_z)
            raise ValueError(f"Unsupported op: {node.op}")
        if isinstance(node, FolQuant):
            q_depth[0] += 1
            v_l = node.var.lower()
            vz = z3.Const(f"v__{v_l}__{q_depth[0]}", E)
            nenv = dict(env)
            nenv[v_l] = vz
            body_z = _to_z3(node.body, nenv)
            return z3.ForAll([vz], body_z) if node.q == "ALL" else z3.Exists([vz], body_z)
        raise ValueError(f"Unsupported AST node: {type(node)}")

    try:
        z_prems = [_to_z3(a, {}) for a in p_asts]
        z_conc = _to_z3(c_ast, {})
    except Exception as exc:
        return "Unknown", {"parse_ok": False, "error": str(exc), "base_inconsistent": False, "ms": round((time.perf_counter() - t0) * 1000.0, 3)}

    # 1. Consistency guard on T
    s_base = z3.Solver()
    s_base.set("timeout", int(timeout_ms))
    s_base.add(*z_prems)
    r_base = s_base.check()
    if r_base == z3.unsat:
        return "Unknown", {"parse_ok": True, "n_prem_skipped": n_skipped, "base_inconsistent": True, "status_base": "unsat", "ms": round((time.perf_counter() - t0) * 1000.0, 3)}

    # 2. Entailment check: T & Not(C) == unsat -> True
    s_t = z3.Solver()
    s_t.set("timeout", int(timeout_ms))
    s_t.add(*z_prems, z3.Not(z_conc))
    r_t = s_t.check()

    # 3. Refutation check: T & C == unsat -> False
    s_f = z3.Solver()
    s_f.set("timeout", int(timeout_ms))
    s_f.add(*z_prems, z_conc)
    r_f = s_f.check()

    dt_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    if r_t == z3.unsat and r_f != z3.unsat:
        verdict = "True"
    elif r_f == z3.unsat and r_t != z3.unsat:
        verdict = "False"
    else:
        verdict = "Unknown"
    return verdict, {
        "parse_ok": True,
        "n_prem_skipped": n_skipped,
        "base_inconsistent": (r_t == z3.unsat and r_f == z3.unsat),
        "status_base": str(r_base),
        "status_t": str(r_t),
        "status_f": str(r_f),
        "timeout": (r_base == z3.unknown or r_t == z3.unknown or r_f == z3.unknown),
        "ms": dt_ms,
    }


def _eval_vsa_folio_mode(
    val_pairs: list[tuple[list[str], str, str]],
    tst_pairs: list[tuple[list[str], str, str]],
    fhrr: FHRRAtomProjector,
    vec_fn,
    *,
    mode: str,
    cos_threshold: float = 0.88,
    contra_cos_threshold: float = 0.98,
) -> tuple[list[str], dict[str, Any]]:
    sig = inspect.signature(score_relational_fol_vsa)
    has_mode = "mode" in sig.parameters

    def _score_one(prems, conc):
        kw = {"cos_threshold": cos_threshold, "contra_cos_threshold": contra_cos_threshold}
        if has_mode:
            kw["mode"] = mode
        return score_relational_fol_vsa(prems, conc, fhrr, vec_fn, **kw)

    val_sc = []
    for p, c, y in val_pairs:
        et, ef, _ = _score_one(p, c)
        val_sc.append((et, ef, y))
    tau, val_acc = calibrate_tau_physical_region(val_sc)

    preds, recs, n_incons, n_parse = [], [], 0, 0
    for p, c, y in tst_pairs:
        t0 = time.perf_counter()
        et, ef, meta = _score_one(p, c)
        ms = (time.perf_counter() - t0) * 1000.0
        pr = decide_tfu_from_e(et, ef, tau)
        preds.append(pr)
        n_incons += int(bool(meta.get("base_inconsistent")))
        n_parse += int(bool(meta.get("parse_ok")))
        recs.append({"gold": y, "pred": pr, "ok": pr == y, "ms": ms, "tok": 0.0})

    sm = summarize_tfu(recs)
    sm.update({
        "mode_arg_supported": has_mode,
        "tau_val60": tau,
        "val60_acc_pct": val_acc,
        "parse_ok_pct": round(100.0 * n_parse / max(1, len(tst_pairs)), 1),
        "base_inconsistent_count": n_incons,
    })
    return preds, sm


def run_section_17d(*, smoke: bool = False) -> dict[str, Any]:
    print("\n" + "=" * 78, flush=True)
    print("SECTION 17D: Phase 10 (FOLIO-203) Exact Z3 vs 2-ary VSA (soft_vsa & exact)", flush=True)
    print("=" * 78, flush=True)
    t0 = time.perf_counter()

    _, val_rows, test_rows = load_clean_splits()
    # Cross-verify test split alignment with results/folio_real_subset.json
    sub = json.loads(FOLIO_SUBSET_PATH.read_text(encoding="utf-8"))
    assert len(sub["test"]) == len(test_rows), f"FOLIO test len mismatch: {len(sub['test'])} vs {len(test_rows)}"
    if smoke:
        val_rows, test_rows = val_rows[:12], test_rows[:25]

    qlora_cache = json.loads(P10_QLORA_CACHE.read_text(encoding="utf-8"))

    def _norm_p(p: str) -> str:
        return "\n".join(l.strip() for l in p.splitlines() if l.strip())

    def _gold_pair(r):
        return [l.strip() for l in r["premises-FOL"].splitlines() if l.strip()], r["conclusion-FOL"].strip(), r["answer"]

    def _qlora_pair(r):
        p = _norm_p(r["premises"])
        pf = qlora_cache["prem_fol_map"][p]
        cf = qlora_cache["conc_fol_map"][f"{p}\n<<<C>>>\n{r['conclusion'].strip()}"]
        return [l.strip() for l in pf.splitlines() if l.strip()], (cf.strip().splitlines()[0].strip() if cf.strip() else ""), r["answer"]

    jl = IntraWordByteJL(d_out=128, seed=2026)
    fhrr = FHRRAtomProjector(d_emb=128, d_freq=128, seed=7070)
    vec_fn = make_byte_jl_vec_fn(jl, device="cpu")

    gold_res = _eval_source_clean("GOLD_FOL", [_gold_pair(r) for r in val_rows], [_gold_pair(r) for r in test_rows], fhrr, vec_fn)
    qlora_res = _eval_source_clean("QLORA_3B_FOL", [_qlora_pair(r) for r in val_rows], [_qlora_pair(r) for r in test_rows], fhrr, vec_fn)

    # 10 adversarial quantifier-swap & parser soundness tests
    adv_cases = [
        ("quant_swap_invalid", ["∀x ∃y Loves(x, y)", "P(a)", "P(b)"], "∃y ∀x Loves(x, y)", "Unknown"),
        ("quant_swap_valid", ["∃y ∀x Loves(x, y)", "P(a)", "P(b)"], "∀x ∃y Loves(x, y)", "True"),
        ("quant_duality", ["∀x ∃y R(x, y)"], "∀x ¬∀y ¬R(x, y)", "True"),
        ("neq_no_collapse", ["a != b", "P(a)"], "P(b)", "Unknown"),
        ("neq_eq_inconsistent_guard", ["a != b", "a = b"], "P(c)", "Unknown"),
        ("modus_tollens", ["∀x (P(x) → Q(x))", "¬Q(a)"], "P(a)", "False"),
        ("xor_elimination", ["P(a) ⊕ Q(a)", "P(a)"], "Q(a)", "False"),
        ("cyrillic_role_swap", ["Mentors(zorv_9x, ксенон_77)"], "Mentors(ксенон_77, zorv_9x)", "Unknown"),
        ("cyrillic_identity", ["Mentors(zorv_9x, ксенон_77)"], "Mentors(zorv_9x, ксенон_77)", "True"),
    ]
    adv_out = []
    has_mode = "mode" in inspect.signature(score_relational_fol_vsa).parameters
    for cname, prems, conc, gold in adv_cases:
        z_v, _ = solve_fol_z3(prems, conc, timeout_ms=500)
        kw_s = {"cos_threshold": 0.88, "contra_cos_threshold": 0.98, **({"mode": "soft_vsa"} if has_mode else {})}
        kw_e = {"cos_threshold": 0.88, "contra_cos_threshold": 0.98, **({"mode": "exact"} if has_mode else {})}
        ets, efs, ms = score_relational_fol_vsa(prems, conc, fhrr, vec_fn, **kw_s)
        ete, efe, me = score_relational_fol_vsa(prems, conc, fhrr, vec_fn, **kw_e)
        vs = "Unknown" if ms.get("base_inconsistent") else decide_tfu_from_e(ets, efs, -8.725)
        ve = "Unknown" if me.get("base_inconsistent") else decide_tfu_from_e(ete, efe, -8.725)
        adv_out.append({
            "case": cname,
            "gold": gold,
            "z3": z_v,
            "vsa_soft": vs,
            "vsa_exact": ve,
            "ok_z3": z_v == gold,
            "ok_soft": vs == gold,
            "ok_exact": ve == gold,
        })

    # Test 10: parser soundness checks (trailing junk + != operator + Cyrillic token preservation)
    p_junk = parse_fol_ast("P(a) garbage")
    p_neq = parse_fol_ast("a != b")
    p_cyr = parse_fol_ast("Mentors(zorv_9x, ксенон_77)")
    parser_ok = (
        p_junk is None
        and p_neq == FolLit("__eq__", ("a", "b"), pol=1)
        and isinstance(p_cyr, FolLit)
        and p_cyr.args == ("zorv_9x", "ксенон_77")
    )
    adv_out.append({
        "case": "parser_soundness_junk_neq_cyrillic",
        "gold": "PASS",
        "junk_is_none": p_junk is None,
        "neq_ast": repr(p_neq),
        "cyr_ast": repr(p_cyr),
        "ok_parser": parser_ok,
    })

    print(
        f"  [Adversarial 10 tests] Z3={sum(1 for x in adv_out[:9] if x['ok_z3'])}/9 | "
        f"VSA_soft={sum(1 for x in adv_out[:9] if x['ok_soft'])}/9 | "
        f"VSA_exact={sum(1 for x in adv_out[:9] if x['ok_exact'])}/9 | parser={parser_ok}",
        flush=True,
    )
    return {
        "gold_fol_folio": gold_res,
        "qlora_3b_fol_folio": qlora_res,
        "adversarial_10": adv_out,
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }


def _eval_source_clean(
    label: str,
    val_p: list[tuple[list[str], str, str]],
    tst_p: list[tuple[list[str], str, str]],
    fhrr: FHRRAtomProjector,
    vec_fn,
) -> dict[str, Any]:
    y_true = [y for _, _, y in tst_p]
    z3_preds, z3_recs, z3_timeouts, z3_incons, z3_parse = [], [], 0, 0, 0
    for p, c, y in tst_p:
        pr, meta = solve_fol_z3(p, c, timeout_ms=500)
        z3_preds.append(pr)
        z3_timeouts += int(bool(meta.get("timeout")))
        z3_incons += int(bool(meta.get("base_inconsistent")))
        z3_parse += int(bool(meta.get("parse_ok")))
        z3_recs.append({"gold": y, "pred": pr, "ok": pr == y, "ms": meta["ms"], "tok": 0.0})
    sm_z3 = summarize_tfu(z3_recs)
    sm_z3.update({
        "timeouts": z3_timeouts,
        "base_inconsistent_count": z3_incons,
        "parse_ok_pct": round(100.0 * z3_parse / max(1, len(tst_p)), 1),
    })

    soft_preds, sm_soft = _eval_vsa_folio_mode(val_p, tst_p, fhrr, vec_fn, mode="soft_vsa")
    exact_preds, sm_exact = _eval_vsa_folio_mode(val_p, tst_p, fhrr, vec_fn, mode="exact")

    agree = {
        "z3_vs_vsa_exact_pct": round(100.0 * sum(a == b for a, b in zip(z3_preds, exact_preds)) / len(y_true), 1),
        "z3_vs_vsa_soft_pct": round(100.0 * sum(a == b for a, b in zip(z3_preds, soft_preds)) / len(y_true), 1),
        "vsa_exact_vs_soft_pct": round(100.0 * sum(a == b for a, b in zip(exact_preds, soft_preds)) / len(y_true), 1),
    }
    mcn = {
        "z3_vs_vsa_exact": mcnemar_exact([a == y for a, y in zip(z3_preds, y_true)], [b == y for b, y in zip(exact_preds, y_true)]),
        "z3_vs_vsa_soft": mcnemar_exact([a == y for a, y in zip(z3_preds, y_true)], [b == y for b, y in zip(soft_preds, y_true)]),
        "vsa_exact_vs_soft": mcnemar_exact([a == y for a, y in zip(exact_preds, y_true)], [b == y for b, y in zip(soft_preds, y_true)]),
    }
    print(f"  [{label} n={len(y_true)}]", flush=True)
    print(f"    Z3 (500ms)     : {sm_z3['overall_pct']:5.1f}% | T/F/U={sm_z3['by_answer']} | {sm_z3['avg_ms']:5.2f} ms | to={z3_timeouts} incons={z3_incons}", flush=True)
    print(f"    VSA soft_vsa   : {sm_soft['overall_pct']:5.1f}% | T/F/U={sm_soft['by_answer']} | {sm_soft['avg_ms']:5.2f} ms | tau={sm_soft['tau_val60']}", flush=True)
    print(f"    VSA exact      : {sm_exact['overall_pct']:5.1f}% | T/F/U={sm_exact['by_answer']} | {sm_exact['avg_ms']:5.2f} ms | tau={sm_exact['tau_val60']}", flush=True)
    print(f"    Agreement={agree}", flush=True)
    return {"z3": sm_z3, "vsa_soft": sm_soft, "vsa_exact": sm_exact, "agreement": agree, "mcnemar": mcn}


# ======================================================================
# 17E: Phase 16B Single-Pass Hook Verification & Per-Benchmark Breakdown
# ======================================================================
def _pw_group(cfg: str) -> str:
    if cfg == "birds-electricity":
        return "BirdsElec_OOD"
    if "NatLang" in cfg:
        return "NatLang"
    return "Standard"


def run_section_17e(dev: torch.device, *, smoke: bool = False) -> dict[str, Any]:
    print("\n" + "=" * 78, flush=True)
    print("SECTION 17E: Phase 16B Single-Pass Hook Check & Honest Per-Benchmark Breakdown", flush=True)
    print("=" * 78, flush=True)
    t0 = time.perf_counter()

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(BACKBONE_ID)
    _, val_rows, test_rows = load_clean_splits()

    S1Cls = _load_system1_cls()
    s1_ck = torch.load(P16B_S1_CKPT, map_location=dev, weights_only=True)
    s1_model = S1Cls(backbone_name=BACKBONE_ID).to(dev).eval()
    s1_model.load_state_dict(s1_ck["state_dict"])

    m_rel = RelationalFOLSpanEncoder().to(dev).eval()
    m_rel.load_state_dict(torch.load(P15_CKPT, map_location=dev, weights_only=True)["state_dict"])

    m_horn = ByteSpanVSAEncoder().to(dev).eval()
    ck11 = torch.load(P11_MULTI_CKPT, map_location=dev, weights_only=True)
    m_horn.load_state_dict(ck11["state_dict"] if "state_dict" in ck11 else ck11)

    m_ws = WholeStoryFOLEncoder(backbone_name=BACKBONE_ID, dropout=0.25).to(dev).eval()
    m_ws.load_state_dict(torch.load(P16_CKPT, map_location=dev, weights_only=True)["state_dict"])

    core = DualProcessVSACore(
        system1=s1_model,
        s1_tokenizer=tokenizer,
        brick1_rel=m_rel,
        brick1_horn=m_horn,
        whole_story=m_ws,
        ws_tokenizer=tokenizer,
        thresholds=DualProcessThresholds(),
        device=dev,
    )

    # Forward hooks counting strict calls per episode!
    call_counts = {"brick1_rel": 0, "brick1_horn": 0, "whole_story": 0, "system1": 0}
    h_rel = m_rel.register_forward_hook(lambda *_: call_counts.__setitem__("brick1_rel", call_counts["brick1_rel"] + 1))
    h_horn = m_horn.register_forward_hook(lambda *_: call_counts.__setitem__("brick1_horn", call_counts["brick1_horn"] + 1))
    h_ws = m_ws.register_forward_hook(lambda *_: call_counts.__setitem__("whole_story", call_counts["whole_story"] + 1))
    h_s1 = s1_model.register_forward_hook(lambda *_: call_counts.__setitem__("system1", call_counts["system1"] + 1))

    # Build all 5 benchmarks
    val_items = [
        {"premises": [l.strip() for l in r["premises"].splitlines() if l.strip()], "conclusion": r["conclusion"].strip(), "gold": r["answer"]}
        for r in (val_rows[:10] if smoke else val_rows)
    ]
    folio_items = [
        {"premises": [l.strip() for l in r["premises"].splitlines() if l.strip()], "conclusion": r["conclusion"].strip(), "gold": r["answer"]}
        for r in (test_rows[:12] if smoke else test_rows)
    ]
    ood_raw = build_relfol_ood_180(n_per_cat=3 if smoke else 30)
    relfol_ood_items = [
        {"premises": list(it["premises"]), "conclusion": it["question"], "gold": it["gold"], "category": it["category"]}
        for it in ood_raw
    ]
    para_raw, _ = build_relfol_para_180(n_per_cat=3 if smoke else 30)
    relfol_para_items = [
        {"premises": list(it["premises"]), "conclusion": it["question"], "gold": it["gold"], "category": it["category"]}
        for it in para_raw
    ]
    pw_raw = json.loads(PW_DATA_PATH.read_text(encoding="utf-8"))["test"]
    if smoke:
        pw_raw = pw_raw[:15]
    pw_items = [
        {"premises": split_sentences(it["theory"]), "conclusion": it["question"].strip(), "gold": it["answer"], "category": _pw_group(it["config"])}
        for it in pw_raw
    ]

    # Warmup all 4 models on steady-state GPU
    for warm_it in (val_items[0], relfol_ood_items[0], pw_items[0]):
        core.solve(warm_it["premises"], warm_it["conclusion"], mode="dual")
        core.solve(warm_it["premises"], warm_it["conclusion"], mode="system1_only")

    benches = [
        ("folio_val_60", val_items),
        ("folio_203", folio_items),
        ("relfol_ood_180", relfol_ood_items),
        ("relfol_para_180", relfol_para_items),
        ("proofwriter_510", pw_items),
    ]
    bench_out: dict[str, Any] = {}
    global_max_calls = {"brick1_rel": 0, "brick1_horn": 0, "whole_story": 0, "system1": 0}

    try:
        for bname, items in benches:
            out: dict[str, Any] = {}
            ok_by_mode: dict[str, list[bool]] = {}
            hook_stats: dict[str, Any] = {}
            for mode in ("system1_only", "system2_only", "dual"):
                recs = []
                routes = collections.Counter()
                s2_fired = s2_ok = 0
                max_c = {"brick1_rel": 0, "brick1_horn": 0, "whole_story": 0, "system1": 0}
                for it in items:
                    for k in call_counts:
                        call_counts[k] = 0
                    res = core.solve(it["premises"], it["conclusion"], mode=mode)
                    for k in call_counts:
                        max_c[k] = max(max_c[k], call_counts[k])
                        global_max_calls[k] = max(global_max_calls[k], call_counts[k])
                    ok = res.answer == it["gold"]
                    routes[res.route] += 1
                    if res.system_used == "System2" and res.route != "S2_Abstain_Unknown":
                        s2_fired += 1
                        s2_ok += int(ok)
                    recs.append({"category": it.get("category", "all"), "gold": it["gold"], "pred": res.answer, "ok": ok, "ms": res.latency_ms, "tok": 0.0})
                sm = summarize_tfu(recs)
                sm["routes"] = dict(routes)
                sm["s2_fired_count"] = s2_fired
                sm["s2_fired_precision_pct"] = round(100.0 * s2_ok / max(1, s2_fired), 1) if s2_fired else None
                out[mode] = sm
                ok_by_mode[mode] = [r["ok"] for r in recs]
                hook_stats[mode] = max_c

            s1_pct = out["system1_only"]["overall_pct"]
            s2_pct = out["system2_only"]["overall_pct"]
            dual_pct = out["dual"]["overall_pct"]
            delta_pp = round(dual_pct - max(s1_pct, s2_pct), 2)
            out["dual_minus_max_single_pp"] = delta_pp
            out["max_hook_calls_per_episode"] = hook_stats
            out["mcnemar_dual_vs_s1"] = mcnemar_exact(ok_by_mode["dual"], ok_by_mode["system1_only"])
            out["mcnemar_dual_vs_s2"] = mcnemar_exact(ok_by_mode["dual"], ok_by_mode["system2_only"])
            bench_out[bname] = out
            print(
                f"  [{bname:16s} n={len(items):3d}] S1={s1_pct:5.1f}% ({out['system1_only']['avg_ms']:4.1f}ms) | "
                f"S2={s2_pct:5.1f}% ({out['system2_only']['avg_ms']:4.1f}ms) | "
                f"Dual={dual_pct:5.1f}% ({out['dual']['avg_ms']:4.1f}ms) | "
                f"dual-max_single={delta_pp:+.1f} pp | hook_max(rel/horn)={hook_stats['dual']['brick1_rel']}/{hook_stats['dual']['brick1_horn']}",
                flush=True,
            )
    finally:
        h_rel.remove()
        h_horn.remove()
        h_ws.remove()
        h_s1.remove()

    single_pass_ok = (global_max_calls["brick1_rel"] <= 1) and (global_max_calls["brick1_horn"] <= 1)
    print(f"  Forward-Hook Single-Pass Verified: {single_pass_ok} (global_max={global_max_calls})", flush=True)
    return {
        "system1_class_used": S1Cls.__name__,
        "single_pass_verified": single_pass_ok,
        "global_max_hook_calls": global_max_calls,
        "thresholds": core.thr.__dict__,
        "benchmarks": bench_out,
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--section", type=str, default="17A,17B,17C,17D,17E", help="Comma-separated sections to run.")
    ap.add_argument("--smoke", action="store_true", help="Fast smoke verification mode.")
    ap.add_argument("--out", type=str, default=str(OUT_PATH), help="Output JSON path.")
    args = ap.parse_args()

    _set_global_seed(2026)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    wanted = {s.strip().upper() for s in args.section.split(",") if s.strip()}
    t_all = time.perf_counter()
    print(f"Phase 17 Expert Verification & Falsification Suite | dev={dev} | smoke={args.smoke} | sections={sorted(wanted)}", flush=True)

    payload: dict[str, Any] = {
        "device": str(dev),
        "gpu_name": torch.cuda.get_device_name(0) if dev.type == "cuda" else "cpu",
        "smoke": bool(args.smoke),
        "torch_version": torch.__version__,
        "sections": {},
    }

    if "17A" in wanted:
        payload["sections"]["17A_brick_b_industrial_showdown"] = run_section_17a(dev, smoke=args.smoke)
        gc.collect()
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    if "17B" in wanted:
        payload["sections"]["17B_relfol_paraphrase_audit"] = run_section_17b(dev, smoke=args.smoke)
        gc.collect()
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    if "17C" in wanted:
        payload["sections"]["17C_brick_v_ram_deconfounded_porter"] = run_section_17c(dev, smoke=args.smoke)
        gc.collect()
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    if "17D" in wanted:
        payload["sections"]["17D_folio_z3_vs_vsa"] = run_section_17d(smoke=args.smoke)

    if "17E" in wanted:
        payload["sections"]["17E_dual_process_hooks_breakdown"] = run_section_17e(dev, smoke=args.smoke)
        gc.collect()
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    payload["total_elapsed_s"] = round(time.perf_counter() - t_all, 1)
    if not args.smoke:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\n[DONE] Saved Phase 17 audit results to {out_p} (total={payload['total_elapsed_s']}s)", flush=True)
    else:
        print(f"\n[SMOKE DONE] total={payload['total_elapsed_s']}s (no final JSON overwritten)", flush=True)


if __name__ == "__main__":
    main()
