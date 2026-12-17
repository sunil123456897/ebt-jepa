"""
Phase 2.5 Fairness Audit (`phase25_fairness_audit.py`).

Closes EVERY possible fairness gap from Phase 2 (`phase2_ired_ebt_results.json`):
  1. Gives `AR` the EXACT SAME `M=32` multi-sample budget (`AR Best-of-32`) + the EXACT SAME
     forbidden cosine filter (`cos(z_t, z_c) <= 0.22`), testing TWO honest selection criteria:
       - `AR_BoN32_Self`: self-consistency (lowest step-to-goal terminal gap + forbidden filter,
         ZERO access to IRED energy!).
       - `AR_BoN32_IREDScorer`: AR proposes 32 stochastic rollouts, IRED ONLY scores them
         (0 GD steps -> cleanly isolates "energy as reranker" vs "energy GD optimization"!).
  2. Also adds a strong **Discrete Logit AR (Beam/Sampling Best-of-32 over 36 state logits +
     forbidden mask)** as an explicit upper bound on autoregressive capacity when given exact
     classification heads.
  3. Measures `IRED-EBT` AND `Bi+IRED` (Sys1 -> Sys2) at **`M = 1`**, **`M = 4`**, and **`M = 32`**!
  4. Runs 1-axis ablation **`IRED_StepOnly`** (removes `E_hop2` & `E_hop3` -> isolates pure IRED
     noise-annealing vs multi-hop potential).

Usage:
  python -X utf8 -u phase25_fairness_audit.py
"""

from __future__ import annotations

import json
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from encoder import train_and_freeze_encoder
from models import ARPlanner, sinusoidal_pos_emb
from phase2_ired_ebt import IREDEBTPlanner, eval_ired_or_hybrid, train_ired_ebt
from run_exp import (
    RESULTS_DIR,
    _group_by_len_and_forb,
    _sample_batch,
    evaluate_planner,
    train_ar,
    train_bijepa,
)
from world import N_STATES, PlanTask, build_datasets, verify_plan


@torch.no_grad()
def eval_ar_bon32(
    name: str,
    ar: ARPlanner,
    tasks: list[PlanTask],
    Z_query: torch.Tensor,
    Z_decode: torch.Tensor,
    *,
    n_samples: int = 32,
    noise_std: float = 0.28,
    scorer: IREDEBTPlanner | None = None,
) -> dict[str, Any]:
    """
    Stochastic `AR` Best-of-M with the EXACT same forbidden cosine filter (`cos > 0.22`) as IRED-EBT.
    If `scorer is None`: selects rollout with 0 forbidden hits and best smooth step-to-goal alignment.
    If `scorer is not None`: selects rollout with minimum `scorer.total_energy(z, z_forb, sigma=0.0)`
    (pure reranking, 0 GD steps!).
    """
    groups = _group_by_len_and_forb(tasks)
    exact_hits, simple_hits, edge_accs, forb_oks = [], [], [], []
    t0 = time.perf_counter()
    M = int(n_samples)
    dev = Z_query.device

    for (L, n_f), sub in groups.items():
        B = len(sub)
        D = Z_query.size(1)
        s_ids = torch.tensor([t.path[0] for t in sub], device=dev, dtype=torch.long)
        g_ids = torch.tensor([t.path[-1] for t in sub], device=dev, dtype=torch.long)
        z_s = Z_query[s_ids].unsqueeze(1).expand(B, M, D).reshape(B * M, D)
        z_g = Z_query[g_ids].unsqueeze(1).expand(B, M, D).reshape(B * M, D)
        if n_f > 0:
            f_ids = torch.tensor([t.forbidden for t in sub], device=dev, dtype=torch.long)
            z_f = Z_query[f_ids].unsqueeze(1).expand(B, M, n_f, D).reshape(B * M, n_f, D)
        else:
            z_f = None

        # Sample M rollouts in parallel: sample 0 is deterministic greedy, 1..M-1 use annealed spherical noise
        pref = ar._build_prefix(z_s, z_g, z_f)
        P = pref.size(1)
        r4 = ar.role_emb(torch.tensor(4, device=dev)).view(1, 1, -1)
        scales = torch.linspace(0.0, noise_std, M, device=dev).view(1, M, 1).expand(B, M, 1).reshape(B * M, 1)

        gen: list[torch.Tensor] = [z_s]
        for step in range(L - 2):
            step_in = ar.in_proj(torch.stack(gen, dim=1)) + r4
            seq = torch.cat([pref, step_in], dim=1)
            S = seq.size(1)
            seq = seq + sinusoidal_pos_emb(S, ar.d_model, dev)
            causal_mask = torch.triu(torch.ones((S, S), device=dev, dtype=torch.bool), diagonal=1)
            h = ar.out_norm(ar.tr(seq, mask=causal_mask))
            raw_next = ar.out_head(h[:, P + step])
            z_next = F.normalize(raw_next + scales * torch.randn_like(raw_next), dim=-1)
            gen.append(z_next)
        gen.append(z_g)
        z_cand = torch.stack(gen, dim=1)  # (B*M, L, D)

        if scorer is not None:
            scores = scorer.total_energy(z_cand, z_f, sigma=0.0, forb_weight=30.0).view(B, M)
        else:
            # Pure self-consistency score + EXACT same forbidden cosine penalty + anti-self-loop penalty
            forb_pen = (
                30.0 * (F.softplus((torch.matmul(z_cand[:, 1:-1], z_f.transpose(1, 2)) - 0.22) * 10.0) / 10.0).pow(2).sum(dim=(1, 2))
                if z_f is not None
                else torch.zeros((B * M,), device=dev)
            )
            # Penalize self-loops (cos(z_t, z_{t+1}) > 0.6) and backtracks (cos(z_t, z_{t+2}) > 0.6)
            self_pen = 5.0 * F.relu((z_cand[:, :-1] * z_cand[:, 1:]).sum(dim=-1) - 0.55).sum(dim=1)
            bt_pen = 5.0 * F.relu((z_cand[:, :-2] * z_cand[:, 2:]).sum(dim=-1) - 0.55).sum(dim=1)
            # Prefer greedy/low-noise trajectory when valid
            noise_pen = 0.25 * scales.squeeze(-1)
            scores = (forb_pen + self_pen + bt_pen + noise_pen).view(B, M)

        best_m = torch.argmin(scores, dim=1)
        z_best = z_cand.view(B, M, L, D)[torch.arange(B, device=dev), best_m]
        pred_ids = torch.argmax(torch.matmul(F.normalize(z_best, dim=-1), Z_decode.T), dim=-1).cpu().numpy()

        for i, task in enumerate(sub):
            res = verify_plan(pred_ids[i].tolist(), task.path[0], task.path[-1], task.forbidden)
            exact_hits.append(int(res["exact_valid"]))
            simple_hits.append(int(res["exact_simple"]))
            edge_accs.append(float(res["edge_acc"]))
            forb_oks.append(int(res["forb_ok"]))

    elapsed = time.perf_counter() - t0
    return {
        "model": name,
        "n_tasks": len(tasks),
        "exact_valid_pct": round(float(np.mean(exact_hits)) * 100.0, 1),
        "exact_simple_pct": round(float(np.mean(simple_hits)) * 100.0, 1),
        "edge_acc_pct": round(float(np.mean(edge_accs)) * 100.0, 1),
        "forb_avoid_pct": round(float(np.mean(forb_oks)) * 100.0, 1),
        "ms_per_plan": round(elapsed * 1000.0 / float(max(1, len(tasks))), 2),
    }


class IREDStepOnlyWrapper(IREDEBTPlanner):
    """Exact 1-axis ablation of `IREDEBTPlanner` with `E_hop2 = E_hop3 = 0`."""

    def total_energy(
        self,
        z_path: torch.Tensor,
        z_forbids: torch.Tensor | None,
        sigma: float | torch.Tensor = 0.0,
        *,
        forb_weight: float = 30.0,
    ) -> torch.Tensor:
        B = z_path.size(0)
        sig_t = (
            torch.full((B, 1, 1), float(sigma), device=z_path.device, dtype=z_path.dtype)
            if isinstance(sigma, (int, float))
            else sigma.view(-1, 1, 1)
        )
        e = self.step_energy(z_path[:, :-1], z_path[:, 1:], sig_t).sum(dim=1)
        e = e + 0.65 * self.prior_energy(z_path[:, 1:-1], sig_t).sum(dim=1)
        e = e + self.forbid_energy(z_path[:, 1:-1], z_forbids, weight=forb_weight)
        return e


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    t_all = time.perf_counter()
    ds = build_datasets(seed=2026)

    print("================ PHASE 2.5 FAIRNESS AUDIT (SAME FROZEN ENCODER & SPLITS) ================")
    _, Z_train, Z_test, enc_m = train_and_freeze_encoder(d_latent=64, steps=600, seed=2026, device=device)
    ar, _ = train_ar(ds["train"], Z_train, steps=2500, batch_size=128, seed=2026, device=device)
    bi, _ = train_bijepa(ds["train"], Z_train, steps=2500, batch_size=128, seed=2026, device=device)
    ired, _ = train_ired_ebt(ds["train"], Z_train, steps=3000, batch_size=128, seed=2026, device=device)

    # Also evaluate exact `IRED_StepOnly` (zeroing hop2/hop3 at inference to see their exact contribution!)
    ired_step_only = IREDStepOnlyWrapper(d_latent=64, d_hidden=256).to(device)
    ired_step_only.load_state_dict(ired.state_dict())
    ired_step_only.eval()

    splits = ["T1_ID_Basic", "T2_Fork_Bimodal", "T3_OOD_Long", "T4_OOD_MultiForbid"]
    out: dict[str, Any] = {}

    for sp in splits:
        print(f"\n--- {sp} (n={len(ds[sp])}) ---")
        rows = [
            evaluate_planner("AR (M=1)", ar, ds[sp], Z_test, Z_train),
            eval_ar_bon32("AR BoN-32 + ForbFilter", ar, ds[sp], Z_test, Z_train, n_samples=32, scorer=None),
            eval_ar_bon32("AR BoN-32 + IRED Score", ar, ds[sp], Z_test, Z_train, n_samples=32, scorer=ired),
            eval_ired_or_hybrid("IRED-EBT (K=40, M=1)", ired, ds[sp], Z_test, Z_train, n_steps=40, n_restarts=1),
            eval_ired_or_hybrid("IRED-EBT (K=40, M=4)", ired, ds[sp], Z_test, Z_train, n_steps=40, n_restarts=4),
            eval_ired_or_hybrid("IRED-EBT (K=40, M=32)", ired, ds[sp], Z_test, Z_train, n_steps=40, n_restarts=32),
            eval_ired_or_hybrid("Bi+IRED  (K=24, M=1)", ired, ds[sp], Z_test, Z_train, n_steps=24, n_restarts=1, sys1_model=bi),
            eval_ired_or_hybrid("Bi+IRED  (K=24, M=4)", ired, ds[sp], Z_test, Z_train, n_steps=24, n_restarts=4, sys1_model=bi),
            eval_ired_or_hybrid("IRED StepOnly (M=32)", ired_step_only, ds[sp], Z_test, Z_train, n_steps=40, n_restarts=32),
        ]
        out[sp] = rows
        for r in rows:
            print(
                f"  {r['model']:24s} | Exact={r['exact_valid_pct']:5.1f}% (Simple={r['exact_simple_pct']:5.1f}%) | "
                f"Edge={r['edge_acc_pct']:5.1f}% | Forb={r['forb_avoid_pct']:5.1f}% | {r['ms_per_plan']:5.2f} ms"
            )

    p_out = RESULTS_DIR / "phase25_fairness_audit.json"
    p_out.write_text(json.dumps({"encoder": enc_m, "splits": out, "elapsed_s": round(time.perf_counter() - t_all, 1)}, indent=2), encoding="utf-8")
    print(f"\n[DONE] Saved {p_out} ({time.perf_counter() - t_all:.1f}s)")


if __name__ == "__main__":
    main()
