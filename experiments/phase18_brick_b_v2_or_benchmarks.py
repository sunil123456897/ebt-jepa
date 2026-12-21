"""
Phase 18 — Brick B v2: Universal Capacity- & Topology-Aware Differentiable Relaxation,
Vectorized GPU 1-Opt/2-Swap Polish, Matched-Wall-Clock Hybrid CP-SAT (`add_hint`), and
Zero-Shot Evaluation on Official OR-Library GAP & QAPLIB Benchmarks.

Sections:
  - 18A: Multi-regime label-free self-play training of `NeuralEnergyCSPPlannerV2`
         strictly on small graphs `N in {10, 12, 14}` across `K in {3, 4, 5, 6}`,
         mixed `cap_slack`, mixed `D_rack` topologies, and 25% 2D-weight GAP-like instances.
  - 18B: Coupled Datacenter CSP OOD showdown (Phase 17A `N=24,32,48` x 3 seeds + 5 hard
         OOD stress regimes) AND matched-total-wall-clock Hybrid CP-SAT (`100 ms` & `250 ms`,
         `num_workers=8`) vs cold `8-worker CP-SAT`.
  - 18C: Official OR-Library Generalized Assignment Problem (`gap1..gap12`, 60 instances),
         verified 60/60 against Beasley's published optima.
  - 18D: Official QAPLIB classic symmetric instances (Lehigh CORAL `data.d`/`soln.d`),
         verified 100% against published `.sln` BKS, compared against SciPy
         `quadratic_assignment` (`faq` & `2opt`, 10 restarts).

Usage:
  python -X utf8 -u experiments/phase18_brick_b_v2_or_benchmarks.py --smoke
  python -X utf8 -u experiments/phase18_brick_b_v2_or_benchmarks.py --section 18A,18B,18C,18D
"""

from __future__ import annotations

import argparse
import gc
import json
import math
from pathlib import Path
import random
import re
import statistics
import sys
import time
from typing import Any
import urllib.request

import scipy.optimize as sp_opt
import scipy.sparse as sp_sparse
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "experiments") not in sys.path:
    sys.path.insert(0, str(ROOT / "experiments"))

from ebt_jepa import (
    CSPSolution,
    NeuralEnergyCSPPlanner,
    NeuralEnergyCSPPlannerV2,
    WeightedCSPInstance,
    evaluate_discrete_assignment,
    generate_weighted_csp,
    solve_csp_cpsat_warmstart,
    solve_csp_physics_ired,
)
from phase13_brick_b_neural_ired_csp import (
    CKPT_PATH as P13_CKPT,
    mcnemar_exact,
    paired_better_test,
    summarize_solutions,
)

P18_CKPT = ROOT / "results" / "phase18_brick_b_v2_universal_csp.pt"
CACHE_PATH = ROOT / "results" / "or_benchmarks_cache.json"
OUT_PATH = ROOT / "results" / "phase18_brick_b_v2_results.json"

GAPINFO_URL = "http://people.brunel.ac.uk/~mastjjb/jeb/orlib/gapinfo.html"
GAP_FILE_URL = "http://people.brunel.ac.uk/~mastjjb/jeb/orlib/files/gap{i}.txt"
QAPLIB_CANDIDATES = [
    "nug12", "nug15", "nug20", "nug30",
    "bur26a", "chr20a", "esc32a", "kra30a",
    "tai20a", "tai30a", "sko42",
]
QAPLIB_DATA_URL = "http://coral.ise.lehigh.edu/wp-content/uploads/2014/07/data.d/{name}.dat"
QAPLIB_SOLN_URL = "http://coral.ise.lehigh.edu/wp-content/uploads/2014/07/soln.d/{name}.sln"


def _set_seed(seed: int) -> None:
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


def _fetch_url(url: str, timeout: int = 12) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read().decode("utf-8", errors="replace")


def _load_or_cache() -> dict[str, Any]:
    if CACHE_PATH.exists():
        return json.loads(CACHE_PATH.read_text(encoding="utf-8"))
    return {"gap": {}, "qap": {}}


def _save_or_cache(cache: dict[str, Any]) -> None:
    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    CACHE_PATH.write_text(json.dumps(cache, indent=2), encoding="utf-8")


# ======================================================================
# 18A: Multi-Regime Label-Free Self-Play Training of Brick B v2
# ======================================================================
def _make_random_2d_rack_distance(k: int, rng: random.Random) -> torch.Tensor:
    pts = [(rng.random(), rng.random()) for _ in range(k)]
    D = torch.zeros((k, k), dtype=torch.float32)
    for i in range(k):
        for j in range(i + 1, k):
            d = math.hypot(pts[i][0] - pts[j][0], pts[i][1] - pts[j][1])
            D[i, j] = D[j, i] = d
    mx = float(D.max().item())
    return D / max(1e-6, mx)


def _generate_diverse_train_instance(rng: random.Random, seed: int) -> WeightedCSPInstance:
    """
    Strictly small (`N in {10, 12, 14}`) multi-regime generator covering:
      - Variable slot count `K in {3, 4, 5, 6}`
      - Variable capacity slack `cap_slack in [1.01, 1.15]`
      - Variable topologies: `linear`, `potts (1 - I)`, and `random 2D metric`
      - 25% heterogeneous 2D slot-dependent resource weights `W_res[u, k]` (GAP-like)
    """
    n_nodes = rng.choice([10, 12, 14])
    n_slots = rng.choice([3, 4, 5, 6])
    cap_slack = rng.uniform(1.01, 1.15)
    is_gap_like = rng.random() < 0.25

    if is_gap_like:
        planted = [i % n_slots for i in range(n_nodes)]
        rng.shuffle(planted)
        w_mat = torch.tensor(
            [[rng.uniform(0.5, 3.0) for _ in range(n_slots)] for _ in range(n_nodes)],
            dtype=torch.float32,
        )
        loads = [sum(float(w_mat[u, c]) for u in range(n_nodes) if planted[u] == c) for c in range(n_slots)]
        cap = torch.tensor([ld * cap_slack for ld in loads], dtype=torch.float32)
        A_hard = torch.zeros((n_nodes, n_nodes), dtype=torch.float32)
        A_aff = torch.zeros((n_nodes, n_nodes), dtype=torch.float32)
        M_forb = torch.zeros((n_nodes, n_slots), dtype=torch.float32)
        U = torch.tensor(
            [[rng.uniform(-2.0, 2.0) for _ in range(n_slots)] for _ in range(n_nodes)],
            dtype=torch.float32,
        )
        D_rack = 1.0 - torch.eye(n_slots, dtype=torch.float32)
        return WeightedCSPInstance(
            A_hard=A_hard,
            A_aff=A_aff,
            M_forb=M_forb,
            U=U,
            weights=w_mat,
            cap=cap,
            D_rack=D_rack,
            planted=planted,
        )

    avg_hard_deg = rng.uniform(0.8 * n_slots, 1.5 * n_slots)
    avg_aff_deg = rng.uniform(3.5, 6.0)
    forb_prob = rng.uniform(0.10, 0.25)
    topo = rng.choice(["linear", "potts", "rand_2d"])
    inst = generate_weighted_csp(
        n_nodes,
        n_slots=n_slots,
        avg_hard_deg=avg_hard_deg,
        avg_aff_deg=avg_aff_deg,
        forb_prob=forb_prob,
        cap_slack=cap_slack,
        use_rack_distance=(topo == "linear"),
        seed=seed,
    )
    if topo == "rand_2d":
        inst.D_rack = _make_random_2d_rack_distance(n_slots, rng)
    return inst


def train_brick_b_v2(
    dev: torch.device,
    *,
    n_train_graphs: int = 1200,
    epochs: int = 20,
    batch_size: int = 24,
    lr: float = 2e-3,
    seed: int = 202618,
) -> tuple[NeuralEnergyCSPPlannerV2, dict[str, Any]]:
    _set_seed(seed)
    rng = random.Random(seed)
    model = NeuralEnergyCSPPlannerV2(d_hid=96, n_init_layers=4, init_scale=0.55).to(dev)
    n_params = sum(p.numel() for p in model.parameters())

    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)
    t0 = time.perf_counter()

    # Label-free self-play target generation strictly on N in {10, 12, 14}
    buckets: dict[tuple[int, int], list[tuple[WeightedCSPInstance, list[int]]]] = {}
    n_feas_sp = 0
    for i in range(int(n_train_graphs)):
        inst = _generate_diverse_train_instance(rng, seed=1800000 + i)
        sol = solve_csp_physics_ired(
            inst,
            n_replicas=64,
            n_steps=45,
            polish_1opt_rounds=8,
            polish_2swap_rounds=4,
            polish_top_r=16,
            normalize_scales=True,
            device=dev,
            seed=i,
        )
        n_feas_sp += int(sol.feasible)
        tgt = sol.assignment if sol.feasible else (inst.planted or sol.assignment)
        buckets.setdefault((inst.n_nodes, inst.n_slots), []).append((inst, tgt))
    t_gen = round(time.perf_counter() - t0, 1)
    print(
        f"  [18A Self-Play Gen] {n_train_graphs} graphs (N in {{10,12,14}}, K in {{3..6}}) "
        f"| feas={n_feas_sp}/{n_train_graphs} ({100.0*n_feas_sp/max(1,n_train_graphs):.1f}%) | {t_gen}s",
        flush=True,
    )

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=int(epochs), eta_min=2e-4)
    ce_curve: list[float] = []
    bucket_keys = sorted(buckets.keys())

    for ep in range(1, int(epochs) + 1):
        model.train()
        ep_loss = 0.0
        nb = 0
        rng.shuffle(bucket_keys)
        for nk in bucket_keys:
            items = buckets[nk]
            rng.shuffle(items)
            k_slots = nk[1]
            for bi in range(0, len(items), batch_size):
                ch = items[bi : bi + batch_size]
                Ah = torch.stack([x[0].A_hard for x in ch]).to(dev)
                Ac = torch.stack([x[0].A_aff for x in ch]).to(dev)
                Mf = torch.stack([x[0].M_forb for x in ch]).to(dev)
                U = torch.stack([x[0].U for x in ch]).to(dev)
                # Ensure all weights in batch are (B, N, K)
                ws = []
                caps = []
                for x_inst, _ in ch:
                    wt = x_inst.weights
                    if wt is None:
                        ws.append(torch.ones((x_inst.n_nodes, k_slots), dtype=torch.float32))
                    elif wt.ndim == 1:
                        ws.append(wt.unsqueeze(-1).expand(x_inst.n_nodes, k_slots))
                    else:
                        ws.append(wt)
                    caps.append(x_inst.cap)
                W = torch.stack(ws).to(dev)
                Cap = torch.stack(caps).to(dev)
                # Use bucket representative topology (or per-instance forward when D_rack varies)
                # Note: D_rack differs per instance inside a bucket if rand_2d/linear/potts mixed,
                # so call per-topo sub-group for exact D_rack fidelity!
                topo_groups: dict[tuple[float, ...], list[int]] = {}
                for li, (x_inst, _) in enumerate(ch):
                    Dt = x_inst.D_rack if x_inst.D_rack is not None else (1.0 - torch.eye(k_slots))
                    # Group exact linear/potts, keep rand_2d singleton or keyed by rounded row
                    key_t = tuple(round(float(v), 3) for v in Dt[0].tolist())
                    topo_groups.setdefault(key_t, []).append(li)
                tgt = torch.tensor([x[1] for x in ch], dtype=torch.long, device=dev)

                loss_sum = torch.zeros((), device=dev)
                for idxs in topo_groups.values():
                    it = torch.tensor(idxs, dtype=torch.long, device=dev)
                    Dt0 = (ch[idxs[0]][0].D_rack if ch[idxs[0]][0].D_rack is not None else (1.0 - torch.eye(k_slots))).to(dev)
                    logits_g = model.predict_basin_logits(
                        Ah[it], Ac[it], Mf[it], U[it],
                        weights=W[it], cap=Cap[it], D_rack=Dt0, noise_std=0.15,
                    )
                    loss_g = F.cross_entropy(logits_g.reshape(-1, k_slots), tgt[it].reshape(-1))
                    loss_sum = loss_sum + loss_g * (len(idxs) / float(len(ch)))

                opt.zero_grad(set_to_none=True)
                loss_sum.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
                ep_loss += float(loss_sum.item())
                nb += 1
        sched.step()
        avg_ce = round(ep_loss / max(1, nb), 4)
        ce_curve.append(avg_ce)
        if ep in (1, max(1, epochs // 2), epochs):
            print(f"  [18A BrickB-v2 ep={ep:2d}/{epochs}] ce={avg_ce:.4f} | total={time.perf_counter()-t0:.1f}s", flush=True)

    peak_vram = round(torch.cuda.max_memory_allocated(dev) / (1024 * 1024), 1) if dev.type == "cuda" else 0.0
    model.eval()
    meta = {
        "n_params": n_params,
        "train_sizes": [10, 12, 14],
        "train_slots": [3, 4, 5, 6],
        "n_train_graphs": int(n_train_graphs),
        "self_play_feas_pct": round(100.0 * n_feas_sp / max(1, n_train_graphs), 1),
        "epochs": int(epochs),
        "ce_first": ce_curve[0] if ce_curve else None,
        "ce_final": ce_curve[-1] if ce_curve else None,
        "ce_curve": ce_curve,
        "peak_vram_mb": peak_vram,
        "self_play_gen_seconds": t_gen,
        "train_seconds": round(time.perf_counter() - t0, 1),
    }
    return model, meta


def run_section_18a(dev: torch.device, *, smoke: bool = False) -> tuple[NeuralEnergyCSPPlannerV2, dict[str, Any]]:
    print("\n" + "=" * 78, flush=True)
    print("SECTION 18A: Brick B v2 Multi-Regime Label-Free Self-Play Training", flush=True)
    print("=" * 78, flush=True)
    n_graphs = 120 if smoke else 1200
    epochs = 6 if smoke else 20
    model, meta = train_brick_b_v2(dev, n_train_graphs=n_graphs, epochs=epochs)
    if not smoke:
        P18_CKPT.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"state_dict": model.state_dict(), "meta": meta}, P18_CKPT)
        print(f"  Saved Brick B v2 checkpoint -> {P18_CKPT.name} ({meta['n_params']:,} params)", flush=True)
    return model, meta


# ======================================================================
# 18B: Coupled CSP OOD Showdown + Matched-Wall-Clock Hybrid CP-SAT
# ======================================================================
def _agg_ms_block(per_seed_summaries: list[dict[str, Any]]) -> dict[str, Any]:
    softs = [x["feasible_soft_cost"] for x in per_seed_summaries if x["feasible_soft_cost"] is not None]
    ratios = [x["soft_ratio_vs_planted"] for x in per_seed_summaries if x["soft_ratio_vs_planted"] is not None]
    return {
        "feasible_pct": _mean_std([x["feasible_pct"] for x in per_seed_summaries]),
        "avg_hard_viol": _mean_std([x["avg_hard_viol"] for x in per_seed_summaries]),
        "feasible_soft_cost": _mean_std(softs) if softs else None,
        "soft_ratio_vs_planted": _mean_std(ratios) if ratios else None,
        "avg_ms": _mean_std([x["avg_ms"] for x in per_seed_summaries]),
    }


def _eval_hybrid_pair(
    insts: list[WeightedCSPInstance],
    planner_v2: NeuralEnergyCSPPlannerV2,
    *,
    budget_ms: float,
    polish_1opt: int = 12,
    polish_2swap: int = 6,
    num_workers: int = 8,
    seed: int = 0,
) -> dict[str, Any]:
    cold_sols: list[CSPSolution] = []
    hyb_sols: list[CSPSolution] = []
    warm_only_sols: list[CSPSolution] = []
    t_warm_list: list[float] = []
    t_cp_rem_list: list[float] = []
    for i, inst in enumerate(insts):
        # Cold multi-worker CP-SAT at exact total wall-clock budget
        c_cold = solve_csp_cpsat_warmstart(
            inst,
            warm_assignment=None,
            time_limit_s=float(budget_ms) / 1000.0,
            num_workers=num_workers,
            seed=seed,
            method_name=f"cpsat_8w_cold_{int(budget_ms)}ms",
        )
        cold_sols.append(c_cold)

        # Hybrid: Brick B v2 (+ vec polish) -> add_hint -> CP-SAT 8w with remaining wall-clock
        w_sol = planner_v2.solve(
            inst,
            n_replicas=256,
            n_steps=45,
            polish_1opt_rounds=polish_1opt,
            polish_2swap_rounds=polish_2swap,
            polish_top_r=32,
            normalize_scales=True,
            seed=seed * 10000 + i,
            method_name="brick_b_v2_pol",
        )
        warm_only_sols.append(w_sol)
        rem_ms = max(10.0, float(budget_ms) - w_sol.latency_ms)
        c_hyb = solve_csp_cpsat_warmstart(
            inst,
            warm_assignment=w_sol.assignment,
            time_limit_s=rem_ms / 1000.0,
            num_workers=num_workers,
            seed=seed,
            method_name=f"hybrid_bbv2_cpsat8w_{int(budget_ms)}ms",
        )
        c_hyb.latency_ms = w_sol.latency_ms + c_hyb.latency_ms
        hyb_sols.append(c_hyb)
        t_warm_list.append(w_sol.latency_ms)
        t_cp_rem_list.append(c_hyb.latency_ms - w_sol.latency_ms)

    planted = [evaluate_discrete_assignment(x, x.planted)[1] for x in insts]
    sm_cold = summarize_solutions(cold_sols, planted)
    sm_warm = summarize_solutions(warm_only_sols, planted)
    sm_hyb = summarize_solutions(hyb_sols, planted)
    sm_hyb["avg_warm_ms"] = round(statistics.mean(t_warm_list), 2)
    sm_hyb["avg_cpsat_rem_ms"] = round(statistics.mean(t_cp_rem_list), 2)
    sm_hyb["used_warm_fallback_count"] = sum(
        1 for s in hyb_sols if s.extra and s.extra.get("used_warm_fallback")
    )
    return {
        "budget_ms": budget_ms,
        "cold_cpsat_8w": sm_cold,
        "warm_only_brick_b_v2": sm_warm,
        "hybrid_bbv2_cpsat_8w": sm_hyb,
        "paired_hybrid_vs_cold": paired_better_test(hyb_sols, cold_sols),
        "mcnemar_feas_hybrid_vs_cold": mcnemar_exact([s.feasible for s in hyb_sols], [s.feasible for s in cold_sols]),
    }


def run_section_18b(
    dev: torch.device,
    planner_v2: NeuralEnergyCSPPlannerV2,
    *,
    smoke: bool = False,
) -> dict[str, Any]:
    print("\n" + "=" * 78, flush=True)
    print("SECTION 18B: Coupled CSP OOD Showdown & Matched-Wall-Clock Hybrid CP-SAT", flush=True)
    print("=" * 78, flush=True)
    t0 = time.perf_counter()

    planner_v1 = NeuralEnergyCSPPlanner(d_hid=96, n_init_layers=4, init_scale=0.55).to(dev).eval()
    planner_v1.load_state_dict(torch.load(P13_CKPT, map_location=dev, weights_only=True)["state_dict"])

    # Warmup GPU kernels thoroughly
    _w = generate_weighted_csp(48, seed=999999)
    planner_v1.solve(_w, n_replicas=64, n_steps=45, seed=0)
    planner_v2.solve(_w, n_replicas=256, n_steps=45, polish_1opt_rounds=12, polish_2swap_rounds=6, polish_top_r=32, seed=0)
    solve_csp_physics_ired(_w, n_replicas=256, n_steps=45, polish_1opt_rounds=12, polish_2swap_rounds=6, polish_top_r=32, normalize_scales=True, device=dev, seed=0)

    # 1. Phase 17A OOD (N=24, 32, 48; K=4)
    n_p17 = 4 if smoke else 50
    seeds = [0] if smoke else [0, 1, 2]
    ood_ns = [24, 32, 48]
    p17_insts: list[WeightedCSPInstance] = []
    for n_nodes in ood_ns:
        for i in range(n_p17):
            p17_insts.append(
                generate_weighted_csp(
                    n_nodes, n_slots=4, avg_hard_deg=4.5, avg_aff_deg=5.0,
                    forb_prob=0.20, cap_slack=1.08, use_rack_distance=True,
                    seed=900000 + 1000 * n_nodes + i,
                )
            )
    p17_planted = [evaluate_discrete_assignment(x, x.planted)[1] for x in p17_insts]

    p17_multi: dict[str, list[dict[str, Any]]] = {
        k: [] for k in (
            "brick_b_v1_m64_raw",
            "pure_physics_m256_raw",
            "brick_b_v2_m256_raw",
            "pure_physics_m256_pol",
            "brick_b_v2_m256_pol",
        )
    }
    p17_s0_sols: dict[str, list[CSPSolution]] = {}
    for s in seeds:
        s_v1 = [planner_v1.solve(x, n_replicas=64, n_steps=45, seed=s * 10000 + i) for i, x in enumerate(p17_insts)]
        s_ph_r = [solve_csp_physics_ired(x, n_replicas=256, n_steps=45, normalize_scales=True, device=dev, seed=s * 10000 + i) for i, x in enumerate(p17_insts)]
        s_v2_r = [planner_v2.solve(x, n_replicas=256, n_steps=45, normalize_scales=True, seed=s * 10000 + i) for i, x in enumerate(p17_insts)]
        s_ph_p = [solve_csp_physics_ired(x, n_replicas=256, n_steps=45, polish_1opt_rounds=12, polish_2swap_rounds=6, polish_top_r=32, normalize_scales=True, device=dev, seed=s * 10000 + i) for i, x in enumerate(p17_insts)]
        s_v2_p = [planner_v2.solve(x, n_replicas=256, n_steps=45, polish_1opt_rounds=12, polish_2swap_rounds=6, polish_top_r=32, normalize_scales=True, seed=s * 10000 + i) for i, x in enumerate(p17_insts)]
        for k, sols in (
            ("brick_b_v1_m64_raw", s_v1),
            ("pure_physics_m256_raw", s_ph_r),
            ("brick_b_v2_m256_raw", s_v2_r),
            ("pure_physics_m256_pol", s_ph_p),
            ("brick_b_v2_m256_pol", s_v2_p),
        ):
            p17_multi[k].append(summarize_solutions(sols, p17_planted))
            if s == seeds[0]:
                p17_s0_sols[k] = sols

    cp8_41 = [solve_csp_cpsat_warmstart(x, time_limit_s=0.041, num_workers=8, seed=0, method_name="cpsat_8w_41ms") for x in p17_insts]
    cp8_250 = [solve_csp_cpsat_warmstart(x, time_limit_s=0.250, num_workers=8, seed=0, method_name="cpsat_8w_250ms") for x in p17_insts]

    p17_summary = {
        "n_ood": len(p17_insts),
        "seeds": seeds,
        "multi_seed": {k: _agg_ms_block(v) for k, v in p17_multi.items()},
        "cpsat_8w_41ms": summarize_solutions(cp8_41, p17_planted),
        "cpsat_8w_250ms": summarize_solutions(cp8_250, p17_planted),
        "seed0_significance": {
            "v2_pol_vs_v1_raw": paired_better_test(p17_s0_sols["brick_b_v2_m256_pol"], p17_s0_sols["brick_b_v1_m64_raw"]),
            "v2_pol_vs_phys_pol": paired_better_test(p17_s0_sols["brick_b_v2_m256_pol"], p17_s0_sols["pure_physics_m256_pol"]),
            "v2_raw_vs_phys_raw": paired_better_test(p17_s0_sols["brick_b_v2_m256_raw"], p17_s0_sols["pure_physics_m256_raw"]),
            "v2_pol_vs_cpsat8w_41ms": paired_better_test(p17_s0_sols["brick_b_v2_m256_pol"], cp8_41),
            "v2_pol_vs_cpsat8w_250ms": paired_better_test(p17_s0_sols["brick_b_v2_m256_pol"], cp8_250),
        },
    }
    print(f"  [18B Phase17A OOD n={len(p17_insts)} x {len(seeds)} seeds]", flush=True)
    for k, v in p17_summary["multi_seed"].items():
        sc_s = f"{v['feasible_soft_cost']['mean']:.2f}±{v['feasible_soft_cost']['std']:.2f}" if v["feasible_soft_cost"] else "None"
        print(f"    {k:24s}: feas={v['feasible_pct']['mean']:5.1f}±{v['feasible_pct']['std']:.1f}% | soft={sc_s} | {v['avg_ms']['mean']:5.1f} ms", flush=True)
    print(f"    {'cpsat_8w_41ms':24s}: feas={p17_summary['cpsat_8w_41ms']['feasible_pct']:5.1f}% | soft={p17_summary['cpsat_8w_41ms']['feasible_soft_cost']:.2f} | {p17_summary['cpsat_8w_41ms']['avg_ms']:5.1f} ms", flush=True)
    print(f"    {'cpsat_8w_250ms':24s}: feas={p17_summary['cpsat_8w_250ms']['feasible_pct']:5.1f}% | soft={p17_summary['cpsat_8w_250ms']['feasible_soft_cost']:.2f} | {p17_summary['cpsat_8w_250ms']['avg_ms']:5.1f} ms", flush=True)

    # 2. Hard OOD Stress Regimes
    n_hard = 4 if smoke else 30
    hard_specs = [
        ("tight_slack_1.01_N48", dict(n_nodes=48, n_slots=4, avg_hard_deg=4.5, avg_aff_deg=5.0, forb_prob=0.20, cap_slack=1.01, use_rack_distance=True)),
        ("dense_hard_deg6.5_N48", dict(n_nodes=48, n_slots=4, avg_hard_deg=6.5, avg_aff_deg=5.0, forb_prob=0.20, cap_slack=1.08, use_rack_distance=True)),
        ("ood_K8_N48", dict(n_nodes=48, n_slots=8, avg_hard_deg=8.0, avg_aff_deg=5.0, forb_prob=0.20, cap_slack=1.08, use_rack_distance=True)),
        ("large_N96_K4", dict(n_nodes=96, n_slots=4, avg_hard_deg=4.5, avg_aff_deg=5.0, forb_prob=0.20, cap_slack=1.08, use_rack_distance=True)),
        ("potts_Drack_N48", dict(n_nodes=48, n_slots=4, avg_hard_deg=4.5, avg_aff_deg=5.0, forb_prob=0.20, cap_slack=1.08, use_rack_distance=False)),
    ]
    hard_out: dict[str, Any] = {}
    hard_insts_map: dict[str, list[WeightedCSPInstance]] = {}
    for rname, kw in hard_specs:
        r_insts = [generate_weighted_csp(**kw, seed=1870000 + i) for i in range(n_hard)]
        hard_insts_map[rname] = r_insts
        r_planted = [evaluate_discrete_assignment(x, x.planted)[1] for x in r_insts]
        multi_r: dict[str, list[dict[str, Any]]] = {
            k: [] for k in ("pure_physics_m256_raw", "brick_b_v2_m256_raw", "pure_physics_m256_pol", "brick_b_v2_m256_pol")
        }
        s0_r: dict[str, list[CSPSolution]] = {}
        for s in seeds:
            sp_r = [solve_csp_physics_ired(x, n_replicas=256, n_steps=45, normalize_scales=True, device=dev, seed=s * 10000 + i) for i, x in enumerate(r_insts)]
            sv_r = [planner_v2.solve(x, n_replicas=256, n_steps=45, normalize_scales=True, seed=s * 10000 + i) for i, x in enumerate(r_insts)]
            sp_p = [solve_csp_physics_ired(x, n_replicas=256, n_steps=45, polish_1opt_rounds=12, polish_2swap_rounds=6, polish_top_r=32, normalize_scales=True, device=dev, seed=s * 10000 + i) for i, x in enumerate(r_insts)]
            sv_p = [planner_v2.solve(x, n_replicas=256, n_steps=45, polish_1opt_rounds=12, polish_2swap_rounds=6, polish_top_r=32, normalize_scales=True, seed=s * 10000 + i) for i, x in enumerate(r_insts)]
            for k, sols in (
                ("pure_physics_m256_raw", sp_r),
                ("brick_b_v2_m256_raw", sv_r),
                ("pure_physics_m256_pol", sp_p),
                ("brick_b_v2_m256_pol", sv_p),
            ):
                multi_r[k].append(summarize_solutions(sols, r_planted))
                if s == seeds[0]:
                    s0_r[k] = sols
        cp_r = [solve_csp_cpsat_warmstart(x, time_limit_s=0.250, num_workers=8, seed=0, method_name="cpsat_8w_250ms") for x in r_insts]
        hard_out[rname] = {
            "n": n_hard,
            "multi_seed": {k: _agg_ms_block(v) for k, v in multi_r.items()},
            "cpsat_8w_250ms": summarize_solutions(cp_r, r_planted),
            "seed0_significance": {
                "v2_raw_vs_phys_raw": paired_better_test(s0_r["brick_b_v2_m256_raw"], s0_r["pure_physics_m256_raw"]),
                "v2_pol_vs_phys_pol": paired_better_test(s0_r["brick_b_v2_m256_pol"], s0_r["pure_physics_m256_pol"]),
                "v2_pol_vs_cpsat8w_250ms": paired_better_test(s0_r["brick_b_v2_m256_pol"], cp_r),
            },
        }
        v2p = hard_out[rname]["multi_seed"]["brick_b_v2_m256_pol"]
        c250 = hard_out[rname]["cpsat_8w_250ms"]
        php = hard_out[rname]["multi_seed"]["pure_physics_m256_pol"]
        print(
            f"  [Hard {rname:22s}] V2+pol={v2p['feasible_pct']['mean']:5.1f}%/{v2p['feasible_soft_cost']['mean'] if v2p['feasible_soft_cost'] else None} ({v2p['avg_ms']['mean']:.1f}ms) | "
            f"Phys+pol={php['feasible_pct']['mean']:5.1f}%/{php['feasible_soft_cost']['mean'] if php['feasible_soft_cost'] else None} ({php['avg_ms']['mean']:.1f}ms) | "
            f"CP-SAT8w250={c250['feasible_pct']:5.1f}%/{c250['feasible_soft_cost']} ({c250['avg_ms']:.1f}ms)",
            flush=True,
        )

    # 3. Matched-Total-Wall-Clock Hybrid Showdown (100 ms & 250 ms)
    std48 = [generate_weighted_csp(48, n_slots=4, avg_hard_deg=4.5, avg_aff_deg=5.0, forb_prob=0.20, cap_slack=1.08, use_rack_distance=True, seed=948000 + i) for i in range(n_hard)]
    hybrid_targets = {
        "std_N48": std48,
        "tight_slack_1.01_N48": hard_insts_map["tight_slack_1.01_N48"],
        "dense_hard_deg6.5_N48": hard_insts_map["dense_hard_deg6.5_N48"],
        "large_N96_K4": hard_insts_map["large_N96_K4"],
    }
    hybrid_out: dict[str, Any] = {}
    print("  [18B Matched-Wall-Clock Hybrid CP-SAT (8 workers)]", flush=True)
    for rname, r_insts in hybrid_targets.items():
        hybrid_out[rname] = {}
        for budget in (100.0, 250.0):
            res_b = _eval_hybrid_pair(r_insts, planner_v2, budget_ms=budget, num_workers=8, seed=0)
            hybrid_out[rname][f"{int(budget)}ms"] = res_b
            cc = res_b["cold_cpsat_8w"]
            hh = res_b["hybrid_bbv2_cpsat_8w"]
            sig = res_b["paired_hybrid_vs_cold"]
            print(
                f"    {rname:22s} @ {int(budget):3d}ms | Cold={cc['feasible_pct']:5.1f}%/{cc['feasible_soft_cost']} ({cc['avg_ms']:.1f}ms) | "
                f"Hyb={hh['feasible_pct']:5.1f}%/{hh['feasible_soft_cost']} ({hh['avg_ms']:.1f}ms = {hh['avg_warm_ms']:.1f}+{hh['avg_cpsat_rem_ms']:.1f}) | "
                f"wins={sig['a_wins']}:{sig['b_wins']} (p={sig['p_value']})",
                flush=True,
            )

    return {
        "phase17a_ood_24_32_48": p17_summary,
        "hard_ood_regimes": hard_out,
        "hybrid_matched_wallclock": hybrid_out,
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }


# ======================================================================
# 18C: Official OR-Library Generalized Assignment Problem (gap1..gap12)
# ======================================================================
def load_orlib_gap60(cache: dict[str, Any]) -> list[dict[str, Any]]:
    """Loads & caches all 60 OR-Library GAP instances (`gap1..gap12`) + Beasley's published optima."""
    if len(cache.get("gap", {}).get("instances", [])) == 60:
        return cache["gap"]["instances"]

    info_html = _fetch_url(GAPINFO_URL)
    info_txt = re.sub(r"<[^>]+>", " ", info_html)
    # Match lines like `c515-1  336`
    opt_map: dict[str, int] = {}
    for m in re.finditer(r"\b(c\d+-\d+)\s+(\d+)\b", info_txt):
        opt_map[m.group(1)] = int(m.group(2))

    instances: list[dict[str, Any]] = []
    for gi in range(1, 13):
        raw = _fetch_url(GAP_FILE_URL.format(i=gi))
        toks = [int(x) for x in raw.split()]
        pos = 0
        p_cnt = toks[pos]
        pos += 1
        for pi in range(1, p_cnt + 1):
            m = toks[pos]
            n = toks[pos + 1]
            pos += 2
            costs = [toks[pos + r * n : pos + (r + 1) * n] for r in range(m)]
            pos += m * n
            res = [toks[pos + r * n : pos + (r + 1) * n] for r in range(m)]
            pos += m * n
            caps = toks[pos : pos + m]
            pos += m
            key_name = f"c{m}{n}-{pi}"
            assert key_name in opt_map, f"Missing published optimum for {key_name}"
            instances.append({
                "file": f"gap{gi}",
                "name": key_name,
                "m_agents": m,
                "n_jobs": n,
                "costs": costs,    # (m, n) maximization profits
                "res": res,        # (m, n) resource consumption
                "caps": caps,      # (m,) capacities
                "opt_max": opt_map[key_name],
            })
        assert pos == len(toks), f"Trailing tokens in gap{gi}: {pos} vs {len(toks)}"

    assert len(instances) == 60, f"Expected 60 GAP instances, got {len(instances)}"
    cache["gap"] = {"source": GAPINFO_URL, "instances": instances}
    _save_or_cache(cache)
    return instances


def _gap_to_csp_instance(rec: dict[str, Any]) -> WeightedCSPInstance:
    m, n = rec["m_agents"], rec["n_jobs"]
    # Maximization profit c[i, j] -> minimize U[j, i] = -c[i, j]
    U = -torch.tensor(rec["costs"], dtype=torch.float32).T.contiguous()       # (n, m)
    w_mat = torch.tensor(rec["res"], dtype=torch.float32).T.contiguous()      # (n, m)
    cap = torch.tensor(rec["caps"], dtype=torch.float32)                      # (m,)
    A_hard = torch.zeros((n, n), dtype=torch.float32)
    A_aff = torch.zeros((n, n), dtype=torch.float32)
    M_forb = torch.zeros((n, m), dtype=torch.float32)
    D_rack = 1.0 - torch.eye(m, dtype=torch.float32)
    return WeightedCSPInstance(A_hard=A_hard, A_aff=A_aff, M_forb=M_forb, U=U, weights=w_mat, cap=cap, D_rack=D_rack)


def _solve_gap_highs(rec: dict[str, Any], *, time_limit_s: float = 0.041) -> CSPSolution:
    t0 = time.perf_counter()
    m, n = rec["m_agents"], rec["n_jobs"]
    costs = rec["costs"]
    res = rec["res"]
    caps = rec["caps"]
    n_vars = n * m
    c_obj = [-float(costs[i][j]) for j in range(n) for i in range(m)]
    rows, cols, vals, b_lo, b_hi = [], [], [], [], []
    r_idx = 0
    for j in range(n):
        for i in range(m):
            rows.append(r_idx)
            cols.append(j * m + i)
            vals.append(1.0)
        b_lo.append(1.0)
        b_hi.append(1.0)
        r_idx += 1
    for i in range(m):
        for j in range(n):
            rows.append(r_idx)
            cols.append(j * m + i)
            vals.append(float(res[i][j]))
        b_lo.append(-math.inf)
        b_hi.append(float(caps[i]))
        r_idx += 1
    A = sp_sparse.csc_matrix((vals, (rows, cols)), shape=(r_idx, n_vars))
    out = sp_opt.milp(
        c=c_obj,
        integrality=[1] * n_vars,
        bounds=sp_opt.Bounds([0.0] * n_vars, [1.0] * n_vars),
        constraints=sp_opt.LinearConstraint(A, b_lo, b_hi),
        options={"time_limit": float(time_limit_s), "mip_rel_gap": 1e-6},
    )
    dt_ms = (time.perf_counter() - t0) * 1000.0
    if out.x is not None:
        assign = [int(max(range(m), key=lambda i: float(out.x[j * m + i]))) for j in range(n)]
    else:
        assign = [0] * n
    inst = _gap_to_csp_instance(rec)
    hv, sc = evaluate_discrete_assignment(inst, assign)
    return CSPSolution(assign, hv, sc, hv <= 1e-4, dt_ms, f"highs_{int(round(time_limit_s*1000))}ms")


def _summarize_gap(recs: list[dict[str, Any]], sols: list[CSPSolution]) -> dict[str, Any]:
    feas = [(r, s) for r, s in zip(recs, sols) if s.feasible]
    gaps = [100.0 * (r["opt_max"] - (-s.soft_cost)) / max(1.0, float(r["opt_max"])) for r, s in feas]
    exact_opt = sum(1 for r, s in feas if abs((-s.soft_cost) - r["opt_max"]) < 1e-3)
    return {
        "n": len(recs),
        "feasible_pct": round(100.0 * len(feas) / max(1, len(recs)), 1),
        "exact_opt_count": exact_opt,
        "mean_gap_to_opt_pct": round(statistics.mean(gaps), 3) if gaps else None,
        "max_gap_to_opt_pct": round(max(gaps), 3) if gaps else None,
        "avg_ms": round(statistics.mean(s.latency_ms for s in sols), 2),
    }


def run_section_18c(
    dev: torch.device,
    planner_v2: NeuralEnergyCSPPlannerV2,
    cache: dict[str, Any],
    *,
    smoke: bool = False,
) -> dict[str, Any]:
    print("\n" + "=" * 78, flush=True)
    print("SECTION 18C: Official OR-Library GAP (gap1..gap12, 60 instances, ZERO-SHOT)", flush=True)
    print("=" * 78, flush=True)
    t0 = time.perf_counter()

    all_recs = load_orlib_gap60(cache)
    recs = all_recs[:10] if smoke else all_recs
    insts = [_gap_to_csp_instance(r) for r in recs]

    # Mandatory Oracle Gate: verify ALL loaded instances against Beasley's published optima!
    oracle_ok = 0
    oracle_fails = []
    for r, inst in zip(recs, insts):
        sol = solve_csp_cpsat_warmstart(inst, time_limit_s=5.0, num_workers=8, seed=0, scale=1, method_name="oracle_cpsat")
        achieved = int(round(-sol.soft_cost))
        if sol.feasible and achieved == r["opt_max"]:
            oracle_ok += 1
        else:
            # Cross-check with HiGHS 5s if CP-SAT timed out
            sh = _solve_gap_highs(r, time_limit_s=5.0)
            ach_h = int(round(-sh.soft_cost))
            if sh.feasible and ach_h == r["opt_max"]:
                oracle_ok += 1
            else:
                oracle_fails.append({"name": r["name"], "opt": r["opt_max"], "cpsat": achieved, "highs": ach_h})
    print(f"  [GAP Oracle Gate] {oracle_ok}/{len(recs)} EXACT matches with Beasley published optima!", flush=True)
    if oracle_fails:
        raise AssertionError(f"OR-Library GAP oracle gate FAILED: {oracle_fails[:5]}")

    # Warmup GPU
    planner_v2.solve(insts[0], n_replicas=256, n_steps=45, polish_1opt_rounds=16, polish_2swap_rounds=8, polish_top_r=32, normalize_scales=True, seed=0)

    sols_by_method: dict[str, list[CSPSolution]] = {
        "pure_physics_m256_raw": [
            solve_csp_physics_ired(x, n_replicas=256, n_steps=45, normalize_scales=True, device=dev, seed=i)
            for i, x in enumerate(insts)
        ],
        "pure_physics_m256_pol": [
            solve_csp_physics_ired(x, n_replicas=256, n_steps=45, polish_1opt_rounds=16, polish_2swap_rounds=8, polish_top_r=32, normalize_scales=True, device=dev, seed=i)
            for i, x in enumerate(insts)
        ],
        "brick_b_v2_m256_raw": [
            planner_v2.solve(x, n_replicas=256, n_steps=45, normalize_scales=True, seed=i)
            for i, x in enumerate(insts)
        ],
        "brick_b_v2_m256_pol": [
            planner_v2.solve(x, n_replicas=256, n_steps=45, polish_1opt_rounds=16, polish_2swap_rounds=8, polish_top_r=32, normalize_scales=True, seed=i)
            for i, x in enumerate(insts)
        ],
        "cpsat_8w_41ms": [
            solve_csp_cpsat_warmstart(x, time_limit_s=0.041, num_workers=8, seed=0, scale=1, method_name="cpsat_8w_41ms")
            for x in insts
        ],
        "cpsat_8w_250ms": [
            solve_csp_cpsat_warmstart(x, time_limit_s=0.250, num_workers=8, seed=0, scale=1, method_name="cpsat_8w_250ms")
            for x in insts
        ],
        "highs_41ms": [_solve_gap_highs(r, time_limit_s=0.041) for r in recs],
        "highs_250ms": [_solve_gap_highs(r, time_limit_s=0.250) for r in recs],
    }

    summary = {m: _summarize_gap(recs, sl) for m, sl in sols_by_method.items()}
    for m, sm in summary.items():
        print(
            f"  {m:24s}: feas={sm['feasible_pct']:5.1f}% | opt={sm['exact_opt_count']:2d}/{len(recs)} | "
            f"gap={sm['mean_gap_to_opt_pct']}% (max={sm['max_gap_to_opt_pct']}%) | {sm['avg_ms']:6.2f} ms",
            flush=True,
        )
    sig = {
        "v2_pol_vs_phys_pol": paired_better_test(sols_by_method["brick_b_v2_m256_pol"], sols_by_method["pure_physics_m256_pol"]),
        "v2_pol_vs_cpsat_41ms": paired_better_test(sols_by_method["brick_b_v2_m256_pol"], sols_by_method["cpsat_8w_41ms"]),
        "v2_pol_vs_highs_41ms": paired_better_test(sols_by_method["brick_b_v2_m256_pol"], sols_by_method["highs_41ms"]),
    }
    return {
        "oracle_verified": f"{oracle_ok}/{len(recs)}",
        "summary": summary,
        "significance": sig,
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }


# ======================================================================
# 18D: Official QAPLIB Classic Symmetric Instances (Lehigh CORAL)
# ======================================================================
def _parse_qap_dat(text: str) -> tuple[int, list[list[float]], list[list[float]]]:
    nums = [float(x) for x in text.split()]
    n = int(round(nums[0]))
    need = 1 + 2 * n * n
    if len(nums) < need:
        raise ValueError(f"QAPLIB dat truncated: got {len(nums)}, need {need}")
    A = [nums[1 + i * n : 1 + (i + 1) * n] for i in range(n)]
    off = 1 + n * n
    B = [nums[off + i * n : off + (i + 1) * n] for i in range(n)]
    return n, A, B


def _parse_qap_sln(text: str) -> tuple[int, float, list[int]]:
    nums = [float(x) for x in text.split()]
    n = int(round(nums[0]))
    bks = float(nums[1])
    perm = [int(round(x)) for x in nums[2 : 2 + n]]
    if min(perm) == 1:
        perm = [p - 1 for p in perm]
    return n, bks, perm


def _qap_obj(A: torch.Tensor, B: torch.Tensor, perm: list[int]) -> float:
    p = torch.tensor(perm, dtype=torch.long)
    return float((A * B[p][:, p]).sum().item())


def load_qaplib_suite(cache: dict[str, Any]) -> list[dict[str, Any]]:
    cached = cache.get("qap", {}).get("instances", [])
    if len(cached) >= 9:
        return cached

    loaded: list[dict[str, Any]] = []
    for name in QAPLIB_CANDIDATES:
        try:
            dat_txt = _fetch_url(QAPLIB_DATA_URL.format(name=name))
            sln_txt = _fetch_url(QAPLIB_SOLN_URL.format(name=name))
            n, A_l, B_l = _parse_qap_dat(dat_txt)
            ns, bks, perm = _parse_qap_sln(sln_txt)
            if n != ns or len(perm) != n or len(set(perm)) != n:
                print(f"  [QAPLIB skip {name}] sln/dat mismatch", flush=True)
                continue
            A = torch.tensor(A_l, dtype=torch.float32)
            B = torch.tensor(B_l, dtype=torch.float32)
            sym_a = float((A - A.T).abs().max().item()) < 1e-6
            sym_b = float((B - B.T).abs().max().item()) < 1e-6
            if not (sym_a and sym_b):
                print(f"  [QAPLIB skip {name}] asymmetric (sym_a={sym_a}, sym_b={sym_b})", flush=True)
                continue
            # Identify direct vs inverse permutation convention against BKS
            inv_perm = [0] * n
            for i, p in enumerate(perm):
                inv_perm[p] = i
            o_dir = _qap_obj(A, B, perm)
            o_inv = _qap_obj(A, B, inv_perm)
            if abs(o_dir - bks) < 1e-3:
                ref_perm = perm
            elif abs(o_inv - bks) < 1e-3:
                ref_perm = inv_perm
            else:
                raise AssertionError(f"QAPLIB {name} BKS mismatch: bks={bks}, dir={o_dir}, inv={o_inv}")
            loaded.append({
                "name": name,
                "n": n,
                "bks": bks,
                "A": A_l,
                "B": B_l,
                "ref_perm": ref_perm,
            })
        except Exception as exc:
            print(f"  [QAPLIB skip {name}] {type(exc).__name__}: {exc}", flush=True)

    assert len(loaded) >= 8, f"Expected >=8 verified QAPLIB instances, got {len(loaded)}"
    cache["qap"] = {"source": QAPLIB_DATA_URL, "instances": loaded}
    _save_or_cache(cache)
    return loaded


def _qap_to_csp_instance(rec: dict[str, Any]) -> WeightedCSPInstance:
    n = rec["n"]
    A = torch.tensor(rec["A"], dtype=torch.float32)
    B = torch.tensor(rec["B"], dtype=torch.float32)
    return WeightedCSPInstance(
        A_hard=torch.zeros((n, n), dtype=torch.float32),
        A_aff=A,
        M_forb=torch.zeros((n, n), dtype=torch.float32),
        U=torch.zeros((n, n), dtype=torch.float32),
        weights=torch.ones(n, dtype=torch.float32),
        cap=torch.ones(n, dtype=torch.float32),
        D_rack=B,
    )


def _solve_scipy_qap(rec: dict[str, Any], *, method: str, restarts: int = 10, seed: int = 0) -> tuple[bool, float, float]:
    import numpy as np

    A_np = np.array(rec["A"], dtype=float)
    B_np = np.array(rec["B"], dtype=float)
    n = rec["n"]
    t0 = time.perf_counter()
    best_fun = float("inf")
    best_perm = list(range(n))
    for r in range(int(restarts)):
        res = sp_opt.quadratic_assignment(A_np, B_np, method=method, options={"rng": np.random.default_rng(seed * 100 + r)})
        if float(res.fun) < best_fun:
            best_fun = float(res.fun)
            best_perm = [int(x) for x in res.col_ind]
    dt_ms = (time.perf_counter() - t0) * 1000.0
    is_perm = len(best_perm) == n and len(set(best_perm)) == n
    return is_perm, best_fun, dt_ms


def run_section_18d(
    dev: torch.device,
    planner_v2: NeuralEnergyCSPPlannerV2,
    cache: dict[str, Any],
    *,
    smoke: bool = False,
) -> dict[str, Any]:
    print("\n" + "=" * 78, flush=True)
    print("SECTION 18D: Official QAPLIB Symmetric Instances (ZERO-SHOT)", flush=True)
    print("=" * 78, flush=True)
    t0 = time.perf_counter()

    all_recs = load_qaplib_suite(cache)
    recs = all_recs[:3] if smoke else all_recs
    insts = [_qap_to_csp_instance(r) for r in recs]

    # Mandatory Oracle Gate: verify 2.0 * evaluate_discrete_assignment(inst, ref_perm)[1] == BKS
    for r, inst in zip(recs, insts):
        hv, sc = evaluate_discrete_assignment(inst, r["ref_perm"])
        assert hv <= 1e-4, f"QAPLIB {r['name']} ref_perm infeasible: hv={hv}"
        assert abs(2.0 * sc - r["bks"]) < 1e-2, f"QAPLIB {r['name']} oracle mismatch: 2*sc={2.0*sc} vs bks={r['bks']}"
    print(f"  [QAPLIB Oracle Gate] {len(recs)}/{len(recs)} EXACT matches with Lehigh CORAL .sln BKS!", flush=True)

    # Warmup GPU
    planner_v2.solve(insts[0], n_replicas=256, n_steps=60, polish_1opt_rounds=max(20, recs[0]["n"]), polish_2swap_rounds=24, polish_top_r=64, normalize_scales=True, seed=0)

    methods = ["pure_physics_qap_m256_pol", "brick_b_v2_qap_m256_pol", "scipy_faq_10r", "scipy_2opt_10r"]
    per_instance: list[dict[str, Any]] = []
    agg: dict[str, dict[str, Any]] = {m: {"feas": [], "gaps": [], "ms": []} for m in methods}

    for i, (r, inst) in enumerate(zip(recs, insts)):
        row: dict[str, Any] = {"name": r["name"], "n": r["n"], "bks": r["bks"]}
        p1_rounds = max(20, r["n"])
        s_ph = solve_csp_physics_ired(
            inst, n_replicas=256, n_steps=60, polish_1opt_rounds=p1_rounds, polish_2swap_rounds=24, polish_top_r=64,
            normalize_scales=True, balance_underflow=0.35, device=dev, seed=i,
        )
        s_v2 = planner_v2.solve(
            inst, n_replicas=256, n_steps=60, polish_1opt_rounds=p1_rounds, polish_2swap_rounds=24, polish_top_r=64,
            normalize_scales=True, balance_underflow=0.35, seed=i,
        )
        f_faq, obj_faq, ms_faq = _solve_scipy_qap(r, method="faq", restarts=10, seed=i)
        f_2op, obj_2op, ms_2op = _solve_scipy_qap(r, method="2opt", restarts=10, seed=i)

        entries = [
            ("pure_physics_qap_m256_pol", s_ph.feasible, 2.0 * s_ph.soft_cost, s_ph.latency_ms),
            ("brick_b_v2_qap_m256_pol", s_v2.feasible, 2.0 * s_v2.soft_cost, s_v2.latency_ms),
            ("scipy_faq_10r", f_faq, obj_faq, ms_faq),
            ("scipy_2opt_10r", f_2op, obj_2op, ms_2op),
        ]
        for m, feas, obj, ms in entries:
            gap = 100.0 * (obj - r["bks"]) / max(1.0, r["bks"]) if feas else None
            row[m] = {"feasible": bool(feas), "obj": round(obj, 1), "gap_pct": round(gap, 2) if gap is not None else None, "ms": round(ms, 2)}
            agg[m]["feas"].append(bool(feas))
            agg[m]["ms"].append(ms)
            if gap is not None:
                agg[m]["gaps"].append(gap)
        per_instance.append(row)
        print(
            f"  [{r['name']:7s} n={r['n']:2d} bks={r['bks']:.0f}] "
            f"Phys={row['pure_physics_qap_m256_pol']['gap_pct']}% ({row['pure_physics_qap_m256_pol']['feasible']}, {row['pure_physics_qap_m256_pol']['ms']:.1f}ms) | "
            f"V2={row['brick_b_v2_qap_m256_pol']['gap_pct']}% ({row['brick_b_v2_qap_m256_pol']['feasible']}, {row['brick_b_v2_qap_m256_pol']['ms']:.1f}ms) | "
            f"FAQ={row['scipy_faq_10r']['gap_pct']}% ({row['scipy_faq_10r']['ms']:.1f}ms) | "
            f"2opt={row['scipy_2opt_10r']['gap_pct']}% ({row['scipy_2opt_10r']['ms']:.1f}ms)",
            flush=True,
        )

    summary = {
        m: {
            "n": len(recs),
            "feasible_pct": round(100.0 * sum(agg[m]["feas"]) / max(1, len(recs)), 1),
            "mean_gap_to_bks_pct": round(statistics.mean(agg[m]["gaps"]), 2) if agg[m]["gaps"] else None,
            "avg_ms": round(statistics.mean(agg[m]["ms"]), 2),
        }
        for m in methods
    }
    return {
        "oracle_verified": f"{len(recs)}/{len(recs)}",
        "summary": summary,
        "per_instance": per_instance,
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--section", type=str, default="18A,18B,18C,18D", help="Comma-separated sections to run.")
    ap.add_argument("--smoke", action="store_true", help="Fast smoke test without overwriting final JSON/ckpt.")
    ap.add_argument("--out", type=str, default=str(OUT_PATH), help="Output JSON path.")
    args = ap.parse_args()

    _set_seed(202618)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    wanted = {s.strip().upper() for s in args.section.split(",") if s.strip()}
    t_all = time.perf_counter()
    print(f"Phase 18 Brick B v2 & Official OR Benchmarks | dev={dev} | smoke={args.smoke} | sections={sorted(wanted)}", flush=True)

    payload: dict[str, Any] = {
        "device": str(dev),
        "gpu_name": torch.cuda.get_device_name(0) if dev.type == "cuda" else "cpu",
        "torch_version": torch.__version__,
        "smoke": bool(args.smoke),
        "sections": {},
    }

    planner_v2: NeuralEnergyCSPPlannerV2 | None = None
    if "18A" in wanted:
        planner_v2, meta_18a = run_section_18a(dev, smoke=args.smoke)
        payload["sections"]["18A_brick_b_v2_training"] = meta_18a
    elif P18_CKPT.exists():
        planner_v2 = NeuralEnergyCSPPlannerV2(d_hid=96, n_init_layers=4, init_scale=0.55).to(dev).eval()
        planner_v2.load_state_dict(torch.load(P18_CKPT, map_location=dev, weights_only=True)["state_dict"])
    else:
        raise FileNotFoundError(f"Missing {P18_CKPT}; run with 18A first.")

    if "18B" in wanted:
        payload["sections"]["18B_coupled_csp_and_hybrid_cpsat"] = run_section_18b(dev, planner_v2, smoke=args.smoke)
        gc.collect()
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    cache = _load_or_cache()
    if "18C" in wanted:
        payload["sections"]["18C_orlib_gap_60"] = run_section_18c(dev, planner_v2, cache, smoke=args.smoke)
        gc.collect()
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    if "18D" in wanted:
        payload["sections"]["18D_qaplib"] = run_section_18d(dev, planner_v2, cache, smoke=args.smoke)

    payload["total_elapsed_s"] = round(time.perf_counter() - t_all, 1)
    if not args.smoke:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\n[DONE] Saved Phase 18 results -> {out_p} (total={payload['total_elapsed_s']}s)", flush=True)
    else:
        print(f"\n[SMOKE DONE] total={payload['total_elapsed_s']}s (no final JSON/ckpt overwritten)", flush=True)


if __name__ == "__main__":
    main()
