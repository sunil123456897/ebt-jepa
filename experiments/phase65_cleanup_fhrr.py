"""
Phase 6.5 Verification (`phase65_cleanup_fhrr.py`):
  Tests the classical VSA / FHRR Cleanup Memory Law directly on Phase 6's messy OOD text!

In Phase 6, `Dual_OpenFHRR` lost >55% of its similarity peak (`pos: 0.98 -> 0.42`) because
multiplicative FHRR phase-binding exponentiates small continuous slot errors:
  `exp(-2.1*(1 - cos_a1) - 2.1*(1 - cos_a2) - 1.82*(1 - cos_pred))`
where `z_pred` noise (`cos = 0.75 -> -0.455` in the exponent) accounts for >50% of the loss!

This script inserts a **1-Step Differentiable Episodic Hopfield Cleanup** (`0` extra parameters,
`0` ground-truth labels, `0` external dictionaries — memory `M_ent, M_pred` is built strictly
from the episode's own rule embeddings `o_r`!) BEFORE FHRR phase-binding, and runs a strict
apples-to-apples ablation on the EXACT SAME messy OOD ProofWriter Horn-DAG (`n = 240`):
  1. `Raw Dual_OpenFHRR` (no cleanup — Phase 6 baseline)
  2. `Partial Cleanup (ARG1+ARG2+POL only, NO z_pred)` — isolates the >50% `z_pred` penalty
  3. `Full 4-Slot Cleanup (ARG1+ARG2+POL+z_pred) -> Dual_OpenFHRR`
  4. `Full 4-Slot Cleanup -> z_sym_open` (no noisy scratch `z_sem` on mono-lingual OOD)

Usage:
  python -X utf8 -u phase65_cleanup_fhrr.py
"""

from __future__ import annotations

import json
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from phase4_horn_dag_ebm import (
    HopfieldHornDAGPlanner,
    HornTask,
    _collate_horn_batch,
    _gen_horn_task,
    symbolic_forward_chain_oracle,
    verify_horn_proof,
)
from phase45_auto_depth_and_unprovable import (
    _compute_auroc,
    _gen_unprovable_task,
    calibrate_threshold_on_val,
    solve_auto_depth_batch,
)
from phase6_open_text_reasoning import (
    OOD_ENTITIES,
    PRED_NAMES,
    PREDICATE_FAMILIES,
    DualChannelOpenTextEncoder,
    RenderedSample,
    build_messy_ood_fact_bank,
    collate_texts_long,
    decode_open_fact_vector,
    render_open_fact,
    train_open_text_encoder,
)
from run_exp import RESULTS_DIR


@torch.no_grad()
def hopfield_cleanup(v: torch.Tensor, memory: torch.Tensor, beta: float = 16.0, n_steps: int = 2) -> torch.Tensor:
    """
    Pure-tensor Modern Continuous Hopfield Cleanup Memory (`Ramsauer et al., 2020`):
      `v <- normalize(softmax(beta * v @ M.T) @ M)`
    Pulls noisy extracted slot vectors (`Coref-JL` ~0.89, open `z_pred` ~0.75) back onto clean
    episode attractors BEFORE multiplicative FHRR phase-binding!
    """
    x = F.normalize(v, dim=-1)
    M = F.normalize(memory, dim=-1)
    for _ in range(n_steps):
        w = F.softmax(float(beta) * torch.matmul(x, M.T), dim=-1)
        x = F.normalize(torch.matmul(w, M), dim=-1)
    return x


@torch.no_grad()
def rebind_with_cleanup(
    enc: DualChannelOpenTextEncoder,
    out_d: dict[str, torch.Tensor],
    *,
    M_ent: torch.Tensor | None = None,
    M_pred: torch.Tensor | None = None,
    clean_args_pol: bool = False,
    clean_pred: bool = False,
    beta_ent: float = 18.0,
    beta_pred: float = 14.0,
    sem_weight: float = 0.15,
    sym_weight: float = 0.85,
) -> dict[str, torch.Tensor]:
    """
    Re-computes `z_slots`, FHRR `z_bind_open`, `z_sym_open`, and `z_dual` after optional
    1-to-2-step Episodic Hopfield Cleanup on `(f_arg1, f_arg2, f_pol, z_pred)`.
    """
    f_a1 = out_d["f_arg1"]
    f_a2 = out_d["f_arg2"]
    z_pred = out_d["z_pred"]
    z_sem = out_d["z_sem"]
    pol_probs = F.softmax(out_d["pol_logits"], dim=-1)
    f_pol = F.normalize(pol_probs @ enc.pol_basis, dim=-1)

    if clean_args_pol:
        assert M_ent is not None
        f_a1 = hopfield_cleanup(f_a1, M_ent, beta=beta_ent, n_steps=2)
        f_a2 = hopfield_cleanup(f_a2, M_ent, beta=beta_ent, n_steps=2)
        # Sharpen polarity onto crisp orthonormal [AFF, NEG] basis
        f_pol = hopfield_cleanup(f_pol, enc.pol_basis, beta=20.0, n_steps=2)

    if clean_pred:
        assert M_pred is not None
        z_pred = hopfield_cleanup(z_pred, M_pred, beta=beta_pred, n_steps=2)

    z_slots = F.normalize(
        f_a1 * enc.role_keys[0].unsqueeze(0)
        + f_a2 * enc.role_keys[1].unsqueeze(0)
        + f_pol * enc.role_keys[2].unsqueeze(0),
        dim=-1,
    )
    sym3 = torch.stack([f_a1, f_a2, f_pol], dim=1)
    theta_open = torch.einsum("bkd,kfd->bf", sym3, enc.fhrr_sym) + torch.matmul(z_pred, enc.fhrr_pred.T)
    z_bind_open = torch.cat([torch.cos(theta_open), torch.sin(theta_open)], dim=-1) / (enc.d_freq ** 0.5)

    z_sym_open = F.normalize(
        torch.cat([(0.08 ** 0.5) * z_slots, (0.89 ** 0.5) * z_bind_open, (0.03 ** 0.5) * z_pred], dim=-1),
        dim=-1,
    )
    z_dual = F.normalize(
        torch.cat([(sem_weight ** 0.5) * z_sem, (sym_weight ** 0.5) * z_sym_open], dim=-1),
        dim=-1,
    )
    return {
        "f_arg1": f_a1,
        "f_arg2": f_a2,
        "f_pol": f_pol,
        "z_pred": z_pred,
        "z_sym_open": z_sym_open,
        "z_dual": z_dual,
    }


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    t_all = time.perf_counter()

    ckpt_path = RESULTS_DIR / "phase6_open_enc.pt"
    if ckpt_path.exists():
        print(f"================ 1. LOADING CACHED PHASE 6 ENCODER ({ckpt_path.name}) ================")
        enc = DualChannelOpenTextEncoder(d_model=128, d_sem=64, d_pred=64, d_slots=128, d_freq=96).to(device)
        enc.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
        enc.eval()
        for p in enc.parameters():
            p.requires_grad_(False)
        enc_meta = {"n_params": sum(p.numel() for p in enc.parameters()), "loaded_cache": True}
    else:
        print("================ 1. TRAINING & CACHING PHASE 6 OPEN-TEXT ENCODER ================")
        enc, enc_meta = train_open_text_encoder(steps=1800, batch_size=48, seed=6060, device=device)
        torch.save(enc.state_dict(), ckpt_path)
        print(f"  [Saved] {ckpt_path} ({enc_meta})")

    print("\n================ 2. BUILDING EXACT PHASE 6 MESSY OOD PROOFWRITER BENCHMARK ================")
    rng = np.random.default_rng(6262)
    ood_facts = build_messy_ood_fact_bank(rng, n_facts=36)
    rule_samples = [render_open_fact(f, rng, view_group="ru_a", force_wrapper=False) for f in ood_facts]
    query_samples: list[RenderedSample] = []
    for idx, f in enumerate(ood_facts):
        cm = ("arg1" if idx % 2 == 0 else "arg2") if (idx % 3 == 0) else None
        dn = (not f.neg) and (idx % 5 == 0)
        query_samples.append(
            render_open_fact(
                f, rng, view_group="ru_b", use_ood_wrappers=True, force_wrapper=True,
                force_coref=cm, force_double_neg=dn,
            )
        )
    rule_txts = [s.text for s in rule_samples]
    query_txts = [s.text for s in query_samples]
    coref_idxs = [i for i, s in enumerate(query_samples) if s.antecedent_span is not None]

    with torch.no_grad():
        o_r = enc(collate_texts_long(rule_txts, device))
        o_q = enc(collate_texts_long(query_txts, device))

        # Episode-local Hopfield Cleanup memory built STRICTLY from the episode's own rules (ZERO labels/dictionaries!)
        M_ent = torch.cat([o_r["f_arg1"], o_r["f_arg2"]], dim=0)   # (72, 128)
        M_pred = o_r["z_pred"]                                      # (36, 64)

        proto_txts = [f"Алла{PREDICATE_FAMILIES[p]['ru_a'][0][1]}Борис" for p in PRED_NAMES]
        pred_protos = enc(collate_texts_long(proto_txts, device))["z_pred"]
        ood_names = [e[0] for e in OOD_ENTITIES]
        ent_keys = torch.stack([enc.span_jl_key(n, torch.device(device)) for n in ood_names], dim=0)

        variants = [
            ("0_Raw_Dual (no cleanup)", False, False, "z_dual"),
            ("1_Cleanup_ArgsPol_Only (no z_pred)", True, False, "z_dual"),
            ("2_Cleanup_Full4Slot -> Dual", True, True, "z_dual"),
            ("3_Cleanup_Full4Slot -> z_sym_open", True, True, "z_sym_open"),
        ]

        # Build val (96) + test (240) Horn-DAG tasks (exact same generator as Phase 6!)
        def _make_mix(n_p: int, n_u: int, tag: str) -> list[HornTask]:
            items: list[HornTask] = []
            for i in range(n_p):
                s_d = [1, 2, 3][i % 3]
                t = _gen_horn_task(
                    rng, n_steps=s_d, n_axioms=5, n_distractors=14,
                    with_trap=(s_d >= 2 and i % 2 == 1), n_extra_forb=1 if s_d >= 3 else 0, split=f"{tag}_S{s_d}",
                )
                assert symbolic_forward_chain_oracle(t) is not None
                items.append(t)
            kinds = ["missing_premise", "blocked_by_forb", "cycle_trap"]
            for i in range(n_u):
                items.append(_gen_unprovable_task(rng, kind=kinds[i % 3], split=f"{tag}_unprov_{kinds[i % 3]}"))
            rng.shuffle(items)
            return items

        val_tasks = _make_mix(48, 48, "val")
        test_tasks = _make_mix(120, 120, "test")

    pl = HopfieldHornDAGPlanner(beta_start=4.0, beta_end=4.0, use_pairwise_bridge=True)
    ar36 = torch.arange(36, device=device)

    print("\n================ 3. PHASE 6.5 ABLATION: EPISODIC HOPFIELD CLEANUP BEFORE FHRR ================")
    ablation_out: dict[str, Any] = {}
    best_r_vec, best_q_vec, best_tau = None, None, -9.0

    for label, c_ap, c_pr, key in variants:
        with torch.no_grad():
            vr = rebind_with_cleanup(enc, o_r, M_ent=M_ent, M_pred=M_pred, clean_args_pol=c_ap, clean_pred=c_pr)
            vq = rebind_with_cleanup(enc, o_q, M_ent=M_ent, M_pred=M_pred, clean_args_pol=c_ap, clean_pred=c_pr)
            zr, zq = vr[key], vq[key]

            # Measure slot & FHRR signal recovery!
            cos_a1 = float((vr["f_arg1"][coref_idxs] * vq["f_arg1"][coref_idxs]).sum(dim=-1).mean().item())
            cos_pr = float((vr["z_pred"] * vq["z_pred"]).sum(dim=-1).mean().item())
            sim_mat = zq @ zr.T
            diag_cos = float(sim_mat.diag().mean().item())
            off_mask = ~torch.eye(36, device=device, dtype=torch.bool)
            max_off = float(sim_mat.masked_fill(~off_mask, -1.0).max(dim=-1).values.mean().item())
            r1 = round(float((torch.argmax(sim_mat, dim=-1) == ar36).float().mean().item() * 100.0), 1)

            dec_exact = 0
            for idx, f_true in enumerate(ood_facts):
                f_dec, _ = decode_open_fact_vector(enc, zq[idx], ood_names, ent_keys, pred_protos)
                if (f_dec.pred, f_dec.arg1, f_dec.arg2, f_dec.neg) == (f_true.pred, f_true.arg1, f_true.arg2, f_true.neg):
                    dec_exact += 1
            dec_acc = round(dec_exact * 100.0 / 36.0, 1)

        v_rec = solve_auto_depth_batch(pl, val_tasks, zr, zq, zr, candidate_depths=(1, 2, 3), lam_depth=0.03, n_gd=60, n_restarts=32)
        tau = calibrate_threshold_on_val(v_rec)
        t_rec = solve_auto_depth_batch(pl, test_tasks, zr, zq, zr, candidate_depths=(1, 2, 3), lam_depth=0.03, n_gd=60, n_restarts=32)
        prov = [r for r in t_rec if r["is_provable"]]
        unp = [r for r in t_rec if not r["is_provable"]]
        auroc = _compute_auroc(np.asarray([r["e_per_step"] for r in prov]), np.asarray([r["e_per_step"] for r in unp]))
        prov_valid = float(np.mean([(r["e_per_step"] <= tau) and r["exact_valid"] for r in prov]) * 100.0)
        unp_ref = float(np.mean([r["e_per_step"] > tau for r in unp]) * 100.0)
        overall = float(
            np.mean([((r["e_per_step"] <= tau) and r["exact_valid"]) if r["is_provable"] else (r["e_per_step"] > tau) for r in t_rec]) * 100.0
        )
        by_d = {
            f"S{sd}": round(float(np.mean([(r["e_per_step"] <= tau) and r["exact_valid"] for r in prov if r["true_S"] == sd]) * 100.0), 1)
            for sd in (1, 2, 3)
        }
        ablation_out[label] = {
            "coref_cos_a1": round(cos_a1, 4),
            "z_pred_cos": round(cos_pr, 4),
            "fhrr_diag_cos": round(diag_cos, 4),
            "fhrr_max_offdiag_cos": round(max_off, 4),
            "align_r1_pct": r1,
            "decoder_exact_pct": dec_acc,
            "tau": round(tau, 3),
            "auroc": round(auroc, 4),
            "prov_valid_pct": round(prov_valid, 1),
            "unprov_refuse_pct": round(unp_ref, 1),
            "overall_exact_pct": round(overall, 1),
            "by_depth": by_d,
        }
        print(
            f"  [{label:36s}] cos(a1={cos_a1:.3f}, pred={cos_pr:.3f}) -> FHRR(pos={diag_cos:.3f}/max_off={max_off:.3f}) | "
            f"R@1={r1:5.1f}% | Dec={dec_acc:5.1f}%"
        )
        print(
            f"      E2E: AUROC={auroc:.4f} | ProvValid={prov_valid:5.1f}% {by_d} | "
            f"UnprovRefuse={unp_ref:5.1f}% | OverallExact={overall:5.1f}% (tau={tau:.2f})"
        )
        if label.startswith("3_"):
            best_r_vec, best_q_vec, best_tau = zr, zq, tau

    # Live decoded messy OOD proof showcase after Full 4-Slot Episodic Hopfield Cleanup!
    print("\n================ 4. LIVE MESSY OOD DECODED PROOF AFTER FULL 4-SLOT CLEANUP ================")
    assert best_r_vec is not None and best_q_vec is not None
    fact_key_to_idx = {(f.pred, f.arg1, f.arg2, f.neg): i for i, f in enumerate(ood_facts)}
    # Pick a provable S=2 task with forbidden trap where all axioms & goal have clean polarity
    demo_prov = None
    for t in test_tasks:
        if t.proof_steps == 2 and len(t.forbidden) > 0:
            best_e, best_obj, best_out = 1e9, 1e9, None
            for S in (1, 2, 3):
                A, P, Q, C, zg, zf = _collate_horn_batch([t], best_r_vec, best_q_vec)
                X, Y, W = pl.plan(A, P, Q, C, zg, zf, n_steps_proof=S, n_gd=60, n_restarts=32)
                with torch.no_grad():
                    e_step = float(pl.total_energy(X, Y, W, A, P, Q, C, zf, beta=28.0).item()) / float(S)
                obj = e_step + 0.03 * float(S)
                if obj < best_obj:
                    best_obj, best_e, best_out = obj, e_step, (S, X[0], Y[0], W[0])
            if best_e <= best_tau:
                demo_prov = (t, best_e, best_out)
                break

    if demo_prov is not None:
        t, best_e, (S_sel, X0, Y0, W0) = demo_prov
        print(f"  [PROVABLE (messy OOD + unseen wrapper + forbidden trap)]")
        print(f"    Messy OOD Goal     : {query_txts[t.goal]!r}")
        print(f"    Messy OOD Forbidden: {[query_txts[f] for f in t.forbidden]}")
        print(f"    Best energy/step   = {best_e:.2f} (tau = {best_tau:.2f}) -> PROVABLE in S*={S_sel}:")
        dec_steps = []
        for j in range(S_sel):
            fx, tx = decode_open_fact_vector(enc, X0[j], ood_names, ent_keys, pred_protos)
            fy, ty = decode_open_fact_vector(enc, Y0[j], ood_names, ent_keys, pred_protos)
            fw, tw = decode_open_fact_vector(enc, W0[j], ood_names, ent_keys, pred_protos)
            print(f"       Шаг {j+1}: [{tx}] ^ [{ty}] -> [{tw}]")
            dec_steps.append((
                fact_key_to_idx.get((fx.pred, fx.arg1, fx.arg2, fx.neg), -1),
                fact_key_to_idx.get((fy.pred, fy.arg1, fy.arg2, fy.neg), -1),
                fact_key_to_idx.get((fw.pred, fw.arg1, fw.arg2, fw.neg), -1),
            ))
        chk = verify_horn_proof(dec_steps, t)
        print(f"       Symbolic verifier on decoded Russian text: exact_valid={chk['exact_valid']} (forb_ok={chk['forb_ok']})")

    p_out = RESULTS_DIR / "phase65_cleanup_fhrr_results.json"
    p_out.write_text(
        json.dumps(
            {
                "encoder": enc_meta,
                "ablation": ablation_out,
                "elapsed_s": round(time.perf_counter() - t_all, 1),
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(f"\n[DONE] Saved {p_out} ({time.perf_counter() - t_all:.1f}s)")


if __name__ == "__main__":
    main()
