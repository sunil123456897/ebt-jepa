"""
Phase 4.5 Verification (`phase45_auto_depth_and_unprovable.py`):
Removes the last two crutches from the continuous Hopfield Horn-DAG reasoner:
  1. **Unknown Proof Depth `S`:** The solver is NEVER told `S`! It searches `S in {1, 2, 3, 4}`
     and selects `S* = argmin_S (E_total(S) / S + lam * S)` (normalized energy per step +
     Occam complexity penalty).
  2. **Unprovable Goal Rejection (`UNPROVABLE`):** Evaluates on a balanced 50/50 mix of
     provable (`S in {1, 2, 3, 4}`) and **adversarially unprovable** tasks of 3 hard types:
       - `Type A (Missing Premise)` : rule for goal exists, 1 premise provable, 2nd missing!
       - `Type B (Blocked by Forb)` : goal WOULD be provable, except the only path hits a forbidden fact!
       - `Type C (Axiomless Cycle)` : circular rules `A^B->C, C^D->A` with neither in axioms!
     Threshold `tau_reject` is calibrated STRICTLY on a separate `val` set (zero test peeking!).

Tests BOTH English (`Z_train`) and Cross-Lingual `RU -> EN` (`Z_test` queries over English rules!).

Usage:
  python -X utf8 -u phase45_auto_depth_and_unprovable.py
"""

from __future__ import annotations

import json
import time
from typing import Any

import numpy as np
import torch

from encoder import train_and_freeze_encoder
from phase4_horn_dag_ebm import (
    HopfieldHornDAGPlanner,
    HornTask,
    _collate_horn_batch,
    _gen_horn_task,
    symbolic_forward_chain_oracle,
    verify_horn_proof,
)
from run_exp import RESULTS_DIR
from world import N_STATES


def _gen_unprovable_task(
    rng: np.random.Generator,
    *,
    kind: str,  # "missing_premise", "blocked_by_forb", "cycle_trap"
    split: str,
) -> HornTask:
    """
    Constructs a genuinely UNPROVABLE Horn task (verified by `symbolic_forward_chain_oracle == None`!)
    so simple heuristics (like checking whether `goal` appears in rule heads) FAIL completely!
    """
    for _ in range(100):
        n_steps = int(rng.choice([2, 3]))
        base = _gen_horn_task(
            rng, n_steps=n_steps, n_axioms=5, n_distractors=14, with_trap=False, n_extra_forb=0, split=split
        )
        axioms = list(base.axioms)
        rules = list(base.rules)
        forb = list(base.forbidden)

        if kind == "missing_premise":
            # Remove one essential axiom needed by step 0 of gt_proof (while keeping all rules intact!)
            ax_drop = base.gt_proof[0][0]
            axioms = [a for a in axioms if a != ax_drop]
            # Add an unrelated replacement axiom so axiom count stays identical (cannot cheat by |A|!)
            used = set(axioms) | {r[0] for r in rules} | {r[1] for r in rules} | {r[2] for r in rules}
            extras = [x for x in range(N_STATES) if x not in used]
            if extras:
                axioms.append(int(rng.choice(extras)))
        elif kind == "blocked_by_forb":
            # Put the critical penultimate derived lemma directly into `forbidden`!
            crit = base.gt_proof[0][2]
            forb = sorted(set(forb) | {crit})
        elif kind == "cycle_trap":
            # Break grounding of step 0 by making its premise depend on the goal itself (vicious cycle!)
            p0, q0, c0 = base.gt_proof[0]
            axioms = [a for a in axioms if a != p0]
            rules.append((base.goal, q0, p0))
            used = set(axioms) | {r[0] for r in rules} | {r[1] for r in rules} | {r[2] for r in rules}
            extras = [x for x in range(N_STATES) if x not in used]
            if extras:
                axioms.append(int(rng.choice(extras)))
        else:
            raise ValueError(kind)

        cand = HornTask(
            axioms=axioms,
            rules=rules,
            goal=base.goal,
            forbidden=forb,
            proof_steps=0,  # unprovable
            gt_proof=[],
            split=split,
        )
        if symbolic_forward_chain_oracle(cand) is None:
            return cand
    raise RuntimeError(f"Failed to generate unprovable task of kind={kind}")


def build_phase45_splits(seed: int = 4545) -> dict[str, list[HornTask]]:
    rng = np.random.default_rng(seed)

    def _make_mix(n_prov: int, n_unprov: int, tag: str) -> list[HornTask]:
        items: list[HornTask] = []
        # Provable across unknown depths S in {1, 2, 3, 4} (equal counts per depth!)
        for i in range(n_prov):
            s_d = [1, 2, 3, 4][i % 4]
            with_trap = s_d >= 2 and (i % 2 == 1)
            t = _gen_horn_task(
                rng,
                n_steps=s_d,
                n_axioms=5,
                n_distractors=14,
                with_trap=with_trap,
                n_extra_forb=1 if s_d >= 3 else 0,
                split=f"{tag}_prov_S{s_d}",
            )
            assert symbolic_forward_chain_oracle(t) is not None
            items.append(t)
        # Adversarial unprovable across all 3 hard types!
        kinds = ["missing_premise", "blocked_by_forb", "cycle_trap"]
        for i in range(n_unprov):
            k = kinds[i % 3]
            items.append(_gen_unprovable_task(rng, kind=k, split=f"{tag}_unprov_{k}"))
        rng.shuffle(items)
        return items

    return {
        "val": _make_mix(64, 64, "val"),
        "test_en": _make_mix(160, 160, "test_en"),
        "test_ru": _make_mix(160, 160, "test_ru"),
    }


def _compute_auroc(scores_pos: np.ndarray, scores_neg: np.ndarray) -> float:
    """Exact AUROC where LOWER energy score = provable (positive), HIGHER = unprovable (negative)."""
    # Invert so higher = provable
    p = -scores_pos
    n = -scores_neg
    wins = (p[:, None] > n[None, :]).astype(np.float64) + 0.5 * (p[:, None] == n[None, :]).astype(np.float64)
    return float(wins.mean())


def solve_auto_depth_batch(
    planner: HopfieldHornDAGPlanner,
    tasks: list[HornTask],
    Z_rules: torch.Tensor,
    Z_query: torch.Tensor,
    Z_decode: torch.Tensor,
    *,
    candidate_depths: tuple[int, ...] = (1, 2, 3, 4),
    lam_depth: float = 0.03,
    n_gd: int = 60,
    n_restarts: int = 32,
) -> list[dict[str, Any]]:
    """
    Runs Hopfield-DAG over ALL `S in candidate_depths` WITHOUT knowing `S`, evaluates the
    exact per-step energy `e_per_step(S) = E_total(S) / S` at sharp readout temperature `beta=28`,
    and picks `S* = argmin_S (e_per_step(S) + lam_depth * S)`.
    """
    n_tot = len(tasks)
    best_obj = np.full(n_tot, 1e9, dtype=np.float64)
    best_e_step = np.full(n_tot, 1e9, dtype=np.float64)
    best_S = np.zeros(n_tot, dtype=np.int64)
    best_proofs: list[list[tuple[int, int, int]]] = [[] for _ in range(n_tot)]

    for S in candidate_depths:
        for st in range(0, n_tot, 32):
            sub = tasks[st : st + 32]
            A, P, Q, C, z_g, z_f = _collate_horn_batch(sub, Z_rules, Z_query)
            X, Y, W = planner.plan(A, P, Q, C, z_g, z_f, n_steps_proof=S, n_gd=n_gd, n_restarts=n_restarts)
            with torch.no_grad():
                # Evaluate exact per-step energy at sharp temperature beta=28.0 for clean Provable/Unprovable separation!
                e_tot = planner.total_energy(X, Y, W, A, P, Q, C, z_f, beta=28.0).cpu().numpy()
            x_ids = torch.argmax(torch.matmul(X, Z_decode.T), dim=-1).cpu().numpy()
            y_ids = torch.argmax(torch.matmul(Y, Z_decode.T), dim=-1).cpu().numpy()
            w_ids = torch.argmax(torch.matmul(W, Z_decode.T), dim=-1).cpu().numpy()

            for i in range(len(sub)):
                idx = st + i
                e_step = float(e_tot[i]) / float(S)
                obj = e_step + float(lam_depth) * float(S)
                if obj < best_obj[idx]:
                    best_obj[idx] = obj
                    best_e_step[idx] = e_step
                    best_S[idx] = S
                    best_proofs[idx] = [
                        (int(x_ids[i, j]), int(y_ids[i, j]), int(w_ids[i, j])) for j in range(S)
                    ]

    out: list[dict[str, Any]] = []
    for i, t in enumerate(tasks):
        is_prov = t.proof_steps > 0
        v_res = verify_horn_proof(best_proofs[i], t) if is_prov else {"exact_valid": False}
        out.append({
            "is_provable": is_prov,
            "true_S": t.proof_steps,
            "pred_S": int(best_S[i]),
            "e_per_step": float(best_e_step[i]),
            "obj": float(best_obj[i]),
            "exact_valid": bool(v_res["exact_valid"]),
            "split": t.split,
        })
    return out


def calibrate_threshold_on_val(val_records: list[dict[str, Any]]) -> float:
    """Strictly val-only threshold selection maximizing balanced accuracy (0 test peeking!)."""
    prov_e = np.asarray([r["e_per_step"] for r in val_records if r["is_provable"]])
    unp_e = np.asarray([r["e_per_step"] for r in val_records if not r["is_provable"]])
    cands = np.quantile(np.concatenate([prov_e, unp_e]), np.linspace(0.05, 0.95, 91))
    best_tau, best_acc = float(cands[0]), -1.0
    for tau in cands:
        acc_p = float((prov_e <= tau).mean())
        acc_u = float((unp_e > tau).mean())
        bal = 0.5 * (acc_p + acc_u)
        if bal > best_acc:
            best_acc = bal
            best_tau = float(tau)
    return best_tau


def summarize_records(records: list[dict[str, Any]], tau: float, label: str) -> dict[str, Any]:
    prov = [r for r in records if r["is_provable"]]
    unp = [r for r in records if not r["is_provable"]]
    pe = np.asarray([r["e_per_step"] for r in prov])
    ue = np.asarray([r["e_per_step"] for r in unp])
    auroc = _compute_auroc(pe, ue)

    # Decision: accept iff e_per_step <= tau, else UNPROVABLE
    refuse_unprov = float(np.mean([r["e_per_step"] > tau for r in unp]) * 100.0)
    accept_prov = float(np.mean([r["e_per_step"] <= tau for r in prov]) * 100.0)
    # End-to-end exact score on provable (must BOTH accept AND produce 100% valid proof at auto-selected S*!)
    e2e_prov_valid = float(np.mean([(r["e_per_step"] <= tau) and r["exact_valid"] for r in prov]) * 100.0)
    raw_prov_valid = float(np.mean([r["exact_valid"] for r in prov]) * 100.0)
    # Combined overall exact decision accuracy over ALL 320 tasks (valid proof on provable + refuse on unprovable)
    overall_exact = float(
        np.mean([
            ((r["e_per_step"] <= tau) and r["exact_valid"]) if r["is_provable"] else (r["e_per_step"] > tau)
            for r in records
        ]) * 100.0
    )

    by_depth = {}
    for s_d in (1, 2, 3, 4):
        sub = [r for r in prov if r["true_S"] == s_d]
        by_depth[f"S{s_d}"] = round(float(np.mean([(r["e_per_step"] <= tau) and r["exact_valid"] for r in sub]) * 100.0), 1)
    by_unp = {}
    for k in ("missing_premise", "blocked_by_forb", "cycle_trap"):
        sub = [r for r in unp if k in r["split"]]
        by_unp[k] = round(float(np.mean([r["e_per_step"] > tau for r in sub]) * 100.0), 1)

    res = {
        "label": label,
        "tau": round(tau, 3),
        "auroc": round(auroc, 4),
        "prov_e_med": round(float(np.median(pe)), 3),
        "unp_e_med": round(float(np.median(ue)), 3),
        "raw_prov_valid_pct": round(raw_prov_valid, 1),
        "e2e_prov_valid_pct": round(e2e_prov_valid, 1),
        "accept_prov_pct": round(accept_prov, 1),
        "refuse_unprov_pct": round(refuse_unprov, 1),
        "overall_exact_pct": round(overall_exact, 1),
        "by_depth": by_depth,
        "by_unprov_type": by_unp,
    }
    print(
        f"  [{label:16s}] AUROC={res['auroc']:.4f} (E_prov={res['prov_e_med']:.2f} vs E_unp={res['unp_e_med']:.2f}, tau={res['tau']:.2f}) | "
        f"ProvValid={res['e2e_prov_valid_pct']:5.1f}% (raw={res['raw_prov_valid_pct']:5.1f}%) | "
        f"UnprovRefuse={res['refuse_unprov_pct']:5.1f}% | OverallExact={res['overall_exact_pct']:5.1f}%"
    )
    print(f"    by_depth={by_depth} | by_unprov_type={by_unp}")
    return res


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    ds = build_phase45_splits(seed=4545)
    _, Z_tr, Z_te, enc_m = train_and_freeze_encoder(d_latent=64, steps=600, seed=2026, device=device)
    print(f"[ENC] {enc_m}")

    # Use our Phase 4 winning warm beta=4.0 planner!
    pl = HopfieldHornDAGPlanner(beta_start=4.0, beta_end=4.0, use_pairwise_bridge=True)

    print("\n================ PHASE 4.5: UNKNOWN DEPTH `S in {1..4}` + UNPROVABLE REFUSAL ================")
    val_en = solve_auto_depth_batch(pl, ds["val"], Z_tr, Z_tr, Z_tr, n_gd=60, n_restarts=32)
    tau_en = calibrate_threshold_on_val(val_en)
    res_val_en = summarize_records(val_en, tau_en, "Val_EN (cal)")

    test_en = solve_auto_depth_batch(pl, ds["test_en"], Z_tr, Z_tr, Z_tr, n_gd=60, n_restarts=32)
    res_test_en = summarize_records(test_en, tau_en, "Test_EN (n=320)")

    # Cross-lingual RU -> EN: calibrate strictly on val_ru (different tasks from test_ru!)
    val_ru = solve_auto_depth_batch(pl, ds["val"], Z_tr, Z_te, Z_tr, n_gd=60, n_restarts=32)
    tau_ru = calibrate_threshold_on_val(val_ru)
    test_ru = solve_auto_depth_batch(pl, ds["test_ru"], Z_tr, Z_te, Z_tr, n_gd=60, n_restarts=32)
    res_test_ru = summarize_records(test_ru, tau_ru, "Test_RU->EN(320)")

    p_out = RESULTS_DIR / "phase45_auto_depth_unprovable.json"
    p_out.write_text(
        json.dumps(
            {
                "encoder": enc_m,
                "val_en": res_val_en,
                "test_en": res_test_en,
                "test_ru": res_test_ru,
                "elapsed_s": round(time.perf_counter() - t0, 1),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\n[DONE] Saved {p_out} ({time.perf_counter() - t0:.1f}s)")


if __name__ == "__main__":
    main()
