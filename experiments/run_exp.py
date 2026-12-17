"""
Phase 1 Falsification Showdown (`run_exp.py`):
  `ARPlanner` vs `BiJEPAPlanner` (bidirectional 1-step baseline) vs `EBTJEPAPlanner`
  over a FROZEN byte-native `GoodViewByteEncoder` (`SIGReg + Cov(z)=I + InfoNCE`).

Tests ALL 4 honest gates:
  1. `T1_ID_Basic`        : unseen (start, goal) pairs at train lengths 4..6
  2. `T2_Fork_Bimodal`    : exact symmetric 2-path detour around central blocker (multimodality!)
  3. `T3_OOD_Long`        : OOD trajectory lengths 7..10 (train max = 6)
  4. `T4_OOD_MultiForbid` : zero-shot composition of 2..3 simultaneous blockers (train max = 1)
  + System-2 compute scaling curve: `EBTJEPAPlanner` at `K = 1, 3, 8, 20, 40` (both M=1 and M=16)!

Usage:
  python -X utf8 -u run_exp.py --smoke
  python -X utf8 -u run_exp.py --full
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from encoder import train_and_freeze_encoder
from models import ARPlanner, BiJEPAPlanner, EBTJEPAPlanner
from world import N_STATES, PlanTask, build_datasets, verify_plan

ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "results"


def _group_by_len_and_forb(tasks: list[PlanTask]) -> dict[tuple[int, int], list[PlanTask]]:
    groups: dict[tuple[int, int], list[PlanTask]] = {}
    for t in tasks:
        key = (len(t.path), len(t.forbidden))
        groups.setdefault(key, []).append(t)
    return groups


def _sample_batch(
    groups: dict[tuple[int, int], list[PlanTask]],
    keys: list[tuple[int, int]],
    probs: np.ndarray,
    Z_cb: torch.Tensor,
    batch_size: int,
    rng: np.random.Generator,
    *,
    z_jitter: float = 0.04,
) -> tuple[torch.Tensor, torch.Tensor | None, list[PlanTask]]:
    k = keys[int(rng.choice(len(keys), p=probs))]
    pool = groups[k]
    idxs = rng.integers(0, len(pool), size=batch_size)
    chosen = [pool[int(i)] for i in idxs]
    p_mat = torch.tensor([t.path for t in chosen], device=Z_cb.device, dtype=torch.long)  # (B, L)
    z_path = Z_cb[p_mat]  # (B, L, D)
    if z_jitter > 0.0:
        z_path = F.normalize(z_path + z_jitter * torch.randn_like(z_path), dim=-1)
    n_f = k[1]
    if n_f > 0:
        f_mat = torch.tensor([t.forbidden for t in chosen], device=Z_cb.device, dtype=torch.long)
        z_forb = Z_cb[f_mat]
        if z_jitter > 0.0:
            z_forb = F.normalize(z_forb + z_jitter * torch.randn_like(z_forb), dim=-1)
    else:
        z_forb = None
    return z_path, z_forb, chosen


def _latent_supervised_loss(pred_mid: torch.Tensor, true_mid: torch.Tensor) -> torch.Tensor:
    """Strong hybrid cosine + in-batch InfoNCE loss for fair AR / Bi-JEPA training."""
    l_cos = (1.0 - (pred_mid * true_mid).sum(dim=-1)).mean()
    B, M, D = pred_mid.shape
    p_flat = pred_mid.reshape(B * M, D)
    t_flat = true_mid.reshape(B * M, D)
    # InfoNCE over batch slots (pushes predictions away from unrelated states!)
    logits = (p_flat @ t_flat.T) / 0.12
    labels = torch.arange(B * M, device=pred_mid.device, dtype=torch.long)
    l_nce = F.cross_entropy(logits, labels)
    return l_cos + 0.15 * l_nce


def train_ar(
    train_tasks: list[PlanTask],
    Z_train: torch.Tensor,
    *,
    steps: int = 2500,
    batch_size: int = 128,
    seed: int = 2026,
    device: str = "cuda",
) -> tuple[ARPlanner, dict[str, Any]]:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    groups = _group_by_len_and_forb(train_tasks)
    keys = sorted(groups.keys())
    probs = np.asarray([len(groups[k]) for k in keys], dtype=np.float64)
    probs /= probs.sum()

    model = ARPlanner(d_latent=Z_train.size(1), d_model=160, n_layers=3, n_heads=4).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=5e-5)

    t0 = time.perf_counter()
    model.train()
    last_loss = 0.0
    for step in range(steps):
        z_path, z_forb, _ = _sample_batch(groups, keys, probs, Z_train, batch_size, rng)
        pred_mid = model.forward_train(z_path, z_forb)
        loss = _latent_supervised_loss(pred_mid, z_path[:, 1:-1])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step == steps - 1 or (step + 1) % max(1, steps // 4) == 0:
            last_loss = float(loss.item())
            print(f"    [ARPlanner     ] step {step+1:4d}/{steps} | loss={last_loss:.4f}")
    model.eval()
    return model, {
        "n_params": sum(p.numel() for p in model.parameters()),
        "train_s": round(time.perf_counter() - t0, 2),
        "last_loss": round(last_loss, 4),
    }


def train_bijepa(
    train_tasks: list[PlanTask],
    Z_train: torch.Tensor,
    *,
    steps: int = 2500,
    batch_size: int = 128,
    seed: int = 2026,
    device: str = "cuda",
) -> tuple[BiJEPAPlanner, dict[str, Any]]:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    groups = _group_by_len_and_forb(train_tasks)
    keys = sorted(groups.keys())
    probs = np.asarray([len(groups[k]) for k in keys], dtype=np.float64)
    probs /= probs.sum()

    model = BiJEPAPlanner(d_latent=Z_train.size(1), d_model=160, n_layers=3, n_heads=4).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=5e-5)

    t0 = time.perf_counter()
    model.train()
    last_loss = 0.0
    for step in range(steps):
        z_path, z_forb, _ = _sample_batch(groups, keys, probs, Z_train, batch_size, rng)
        L = z_path.size(1)
        pred_mid = model.forward_mid(z_path[:, 0], z_path[:, -1], z_forb, target_len=L)
        loss = _latent_supervised_loss(pred_mid, z_path[:, 1:-1])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step == steps - 1 or (step + 1) % max(1, steps // 4) == 0:
            last_loss = float(loss.item())
            print(f"    [BiJEPAPlanner ] step {step+1:4d}/{steps} | loss={last_loss:.4f}")
    model.eval()
    return model, {
        "n_params": sum(p.numel() for p in model.parameters()),
        "train_s": round(time.perf_counter() - t0, 2),
        "last_loss": round(last_loss, 4),
    }


def train_ebt_jepa(
    train_tasks: list[PlanTask],
    Z_train: torch.Tensor,
    *,
    steps: int = 2500,
    batch_size: int = 128,
    train_gd_steps: int = 3,
    seed: int = 2026,
    device: str = "cuda",
) -> tuple[EBTJEPAPlanner, dict[str, Any]]:
    """
    Trains `EBTJEPAPlanner` via:
      1. Compositional contrastive energy shaping (`E_step`, `E_triple`, `E_prior`) using ONLY
         states/transitions observed inside `train_tasks` (ZERO extra graph oracle!).
      2. Differentiable EBT unrolled Riemannian GD (`K=3`, `create_graph=True`) from noisy
         midpoints -> aligns gradient field directly with valid trajectories.
      3. Contrastive Divergence (CD) negative mining from random spherical starts -> fills in
         spurious off-manifold energy wells!
    """
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    groups = _group_by_len_and_forb(train_tasks)
    keys = sorted(groups.keys())
    probs = np.asarray([len(groups[k]) for k in keys], dtype=np.float64)
    probs /= probs.sum()

    # Pre-collect empirical valid edges & triples strictly from `train_tasks`!
    obs_edges = sorted({(t.path[i], t.path[i + 1]) for t in train_tasks for i in range(len(t.path) - 1)})
    obs_edge_set = set(obs_edges)
    obs_states = sorted({s for t in train_tasks for s in t.path})
    # Invalid pairs (non-edges + self-loops) strictly inferred from non-observed transitions
    non_edges = [(u, v) for u in obs_states for v in obs_states if (u, v) not in obs_edge_set]
    pos_e_t = torch.tensor(obs_edges, device=device, dtype=torch.long)
    neg_e_t = torch.tensor(non_edges, device=device, dtype=torch.long)

    model = EBTJEPAPlanner(d_latent=Z_train.size(1), d_hidden=256).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1.2e-3, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=5e-5)

    t0 = time.perf_counter()
    model.train()
    last_loss = 0.0
    D = Z_train.size(1)

    for step in range(steps):
        z_path, z_forb, _ = _sample_batch(groups, keys, probs, Z_train, batch_size, rng, z_jitter=0.04)
        B, L, _ = z_path.shape
        n_mid = L - 2

        # --- (1) Contrastive Energy Shaping (purely from train_tasks transitions) ---
        # 1a. E_step: valid edges vs non-edges + self-loops + interpolated mid-void pairs
        ip = torch.randint(0, pos_e_t.size(0), (batch_size * 2,), device=device)
        ineg = torch.randint(0, neg_e_t.size(0), (batch_size * 2,), device=device)
        zu_p = F.normalize(Z_train[pos_e_t[ip, 0]] + 0.04 * torch.randn((batch_size * 2, D), device=device), dim=-1)
        zv_p = F.normalize(Z_train[pos_e_t[ip, 1]] + 0.04 * torch.randn((batch_size * 2, D), device=device), dim=-1)
        zu_n = F.normalize(Z_train[neg_e_t[ineg, 0]] + 0.04 * torch.randn((batch_size * 2, D), device=device), dim=-1)
        zv_n = F.normalize(Z_train[neg_e_t[ineg, 1]] + 0.04 * torch.randn((batch_size * 2, D), device=device), dim=-1)
        # Also self-loops explicitly penalized
        e_step_pos = model.step_energy(zu_p, zv_p)
        e_step_neg = model.step_energy(zu_n, zv_n)
        e_self = model.step_energy(zu_p[:batch_size], zu_p[:batch_size])
        l_step = (
            F.softplus(e_step_pos - e_step_neg + 1.5).mean()
            + 0.5 * F.softplus(e_step_pos[:batch_size] - e_self + 2.0).mean()
        )

        # 1b. E_triple: real triples (z_{t-1}, z_t, z_{t+1}) vs backtrack (z_{t-1}, z_t, z_{t-1}) & shuffled mid
        zp = z_path[:, :-2].reshape(-1, D)
        zc = z_path[:, 1:-1].reshape(-1, D)
        zn = z_path[:, 2:].reshape(-1, D)
        perm_m = torch.randperm(zc.size(0), device=device)
        e_tr_pos = model.triple_energy(zp, zc, zn)
        e_tr_back = model.triple_energy(zp, zc, zp)
        e_tr_bad = model.triple_energy(zp, zc[perm_m], zn)
        l_triple = (
            F.softplus(e_tr_pos - e_tr_back + 1.5).mean()
            + F.softplus(e_tr_pos - e_tr_bad + 1.5).mean()
        )

        # 1c. E_prior: real concept vectors vs spherical interpolations (kills L2-average ambiguity!) + random sphere
        z_real = z_path.reshape(-1, D)
        idx_a = torch.randint(0, z_real.size(0), (z_real.size(0),), device=device)
        idx_b = torch.randint(0, z_real.size(0), (z_real.size(0),), device=device)
        alpha = torch.empty((z_real.size(0), 1), device=device).uniform_(0.25, 0.75)
        z_interp = F.normalize(alpha * z_real[idx_a] + (1.0 - alpha) * z_real[idx_b], dim=-1)
        z_rand = F.normalize(torch.randn_like(z_real), dim=-1)
        e_pr_pos = model.prior_energy(z_real)
        e_pr_interp = model.prior_energy(z_interp)
        e_pr_rand = model.prior_energy(z_rand)
        l_prior = (
            F.softplus(e_pr_pos - e_pr_interp + 1.2).mean()
            + F.softplus(e_pr_pos - e_pr_rand + 1.5).mean()
        )

        # --- (2) Differentiable EBT Unrolled Riemannian GD (K=train_gd_steps, create_graph=True!) ---
        # Corrupt midpoints with heavy spherical noise so gradient MUST navigate back to valid plan
        mix = torch.empty((B, n_mid, 1), device=device).uniform_(0.20, 0.65)
        z_noisy = F.normalize(mix * z_path[:, 1:-1] + (1.0 - mix) * torch.randn((B, n_mid, D), device=device), dim=-1)
        z_ref, e_ref = model.riemannian_gd(
            z_path[:, 0],
            z_path[:, -1],
            z_noisy,
            z_forb,
            n_steps=train_gd_steps,
            noise_scale=0.0,
            create_graph=True,
        )
        l_ebt_gd = (1.0 - (z_ref[:, 1:-1] * z_path[:, 1:-1]).sum(dim=-1)).mean()

        # --- (3) Contrastive Divergence (CD) Negative Mining from Pure Random Starts ---
        z_rand_mid = F.normalize(torch.randn((B, n_mid, D), device=device), dim=-1)
        z_cd_neg, _ = model.riemannian_gd(
            z_path[:, 0],
            z_path[:, -1],
            z_rand_mid,
            z_forb,
            n_steps=train_gd_steps + 1,
            noise_scale=0.10,
            create_graph=False,
        )
        z_cd_neg = z_cd_neg.detach()
        e_pos_tot = model.total_energy(z_path, z_forb)
        e_neg_tot = model.total_energy(z_cd_neg, z_forb)
        # Only push up CD negatives that are NOT already close to the ground-truth trajectory
        dist_neg = (1.0 - (z_cd_neg[:, 1:-1] * z_path[:, 1:-1]).sum(dim=-1)).mean(dim=1)
        far_mask = (dist_neg > 0.15).float()
        l_cd = (F.softplus((e_pos_tot - e_neg_tot) / float(L) + 1.0) * far_mask).mean()

        # Light energy magnitude anchor so energies never drift to +-inf
        l_reg = 0.01 * (e_step_pos.pow(2).mean() + e_tr_pos.pow(2).mean() + e_pr_pos.pow(2).mean())

        loss = l_step + 0.7 * l_triple + 0.7 * l_prior + 1.5 * l_ebt_gd + 0.8 * l_cd + l_reg

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()

        if step == steps - 1 or (step + 1) % max(1, steps // 4) == 0:
            last_loss = float(loss.item())
            eta_v = float(model.log_step_size.exp().item())
            print(
                f"    [EBTJEPAPlanner] step {step+1:4d}/{steps} | loss={last_loss:.4f} "
                f"(step={l_step.detach().item():.3f}, gd={l_ebt_gd.detach().item():.3f}, cd={l_cd.detach().item():.3f}, eta={eta_v:.2f})"
            )

    model.eval()
    return model, {
        "n_params": sum(p.numel() for p in model.parameters()),
        "train_s": round(time.perf_counter() - t0, 2),
        "last_loss": round(last_loss, 4),
    }


def evaluate_planner(
    model_name: str,
    planner: torch.nn.Module,
    tasks: list[PlanTask],
    Z_query: torch.Tensor,   # held-out test embeddings (36, D)
    Z_decode: torch.Tensor,  # codebook for external decoding (36, D)
    *,
    ebt_k: int = 20,
    ebt_restarts: int = 16,
) -> dict[str, Any]:
    """Evaluates any planner on a list of PlanTasks using held-out embeddings + exact external verifier."""
    groups = _group_by_len_and_forb(tasks)
    exact_hits: list[int] = []
    simple_hits: list[int] = []
    edge_accs: list[float] = []
    forb_oks: list[int] = []
    t0 = time.perf_counter()

    for (L, n_f), sub in groups.items():
        s_ids = torch.tensor([t.path[0] for t in sub], device=Z_query.device, dtype=torch.long)
        g_ids = torch.tensor([t.path[-1] for t in sub], device=Z_query.device, dtype=torch.long)
        z_s = Z_query[s_ids]
        z_g = Z_query[g_ids]
        if n_f > 0:
            f_ids = torch.tensor([t.forbidden for t in sub], device=Z_query.device, dtype=torch.long)
            z_f = Z_query[f_ids]
        else:
            z_f = None

        if isinstance(planner, EBTJEPAPlanner):
            z_pred = planner.plan(z_s, z_g, z_f, target_len=L, n_steps=ebt_k, n_restarts=ebt_restarts)
        else:
            z_pred = planner.plan(z_s, z_g, z_f, target_len=L)

        # External nearest-neighbor decode against held-out codebook (identical for ALL models!)
        sims = torch.matmul(F.normalize(z_pred, dim=-1), Z_decode.T)  # (B, L, 36)
        pred_ids = torch.argmax(sims, dim=-1).cpu().numpy()

        for i, task in enumerate(sub):
            res = verify_plan(pred_ids[i].tolist(), task.path[0], task.path[-1], task.forbidden)
            exact_hits.append(int(res["exact_valid"]))
            simple_hits.append(int(res["exact_simple"]))
            edge_accs.append(float(res["edge_acc"]))
            forb_oks.append(int(res["forb_ok"]))

    elapsed = time.perf_counter() - t0
    return {
        "model": model_name,
        "n_tasks": len(tasks),
        "exact_valid_pct": round(float(np.mean(exact_hits)) * 100.0, 1),
        "exact_simple_pct": round(float(np.mean(simple_hits)) * 100.0, 1),
        "edge_acc_pct": round(float(np.mean(edge_accs)) * 100.0, 1),
        "forb_avoid_pct": round(float(np.mean(forb_oks)) * 100.0, 1),
        "ms_per_plan": round(elapsed * 1000.0 / float(max(1, len(tasks))), 2),
    }


def run_smoke(device: str) -> None:
    print("[SMOKE] Verifying world splits, verifier, frozen Good-View encoder, and 2nd-order EBT grads...")
    ds = build_datasets(seed=2026)
    # 1. Verify zero leakage of T1/T2 (start, goal) pairs in train, and strict OOD lengths/blockers
    tr_pairs = {(t.path[0], t.path[-1]) for t in ds["train"]}
    t1_pairs = {(t.path[0], t.path[-1]) for t in ds["T1_ID_Basic"]}
    t2_pairs = {(t.path[0], t.path[-1]) for t in ds["T2_Fork_Bimodal"]}
    assert tr_pairs.isdisjoint(t1_pairs), "Leakage: T1 pair in train!"
    assert tr_pairs.isdisjoint(t2_pairs), "Leakage: T2 fork pair in train!"
    assert max(len(t.path) for t in ds["train"]) == 6
    assert min(len(t.path) for t in ds["T3_OOD_Long"]) == 7
    assert max(len(t.forbidden) for t in ds["train"]) == 1
    assert min(len(t.forbidden) for t in ds["T4_OOD_MultiForbid"]) == 2
    for split, items in ds.items():
        for it in items:
            v = verify_plan(it.path, it.path[0], it.path[-1], it.forbidden)
            assert v["exact_valid"], f"Invalid GT task in {split}: {it}"
    print(
        f"  [PASS] Datasets valid & leak-free: train={len(ds['train'])}, "
        f"T1={len(ds['T1_ID_Basic'])}, T2_Fork={len(ds['T2_Fork_Bimodal'])}, "
        f"T3_OOD_Long={len(ds['T3_OOD_Long'])}, T4_MultiForb={len(ds['T4_OOD_MultiForbid'])}"
    )

    # 2. Smoke train encoder & verify compositional RU held-out R@1 + non-collapsed erank
    enc, Z_tr, Z_te, enc_m = train_and_freeze_encoder(d_latent=64, steps=180, device=device)
    print(f"  [PASS] Frozen Good-View Enc: {enc_m}")
    assert enc_m["erank"] > 10.0 and enc_m["max_offdiag_cos"] < 0.65, f"Encoder collapsed: {enc_m}"

    # 3. Smoke-check all 3 planners + 2nd-order gradient flow in EBTJEPAPlanner
    ar, m_ar = train_ar(ds["train"][:400], Z_tr, steps=30, batch_size=64, device=device)
    bi, m_bi = train_bijepa(ds["train"][:400], Z_tr, steps=30, batch_size=64, device=device)
    ebt, m_ebt = train_ebt_jepa(ds["train"][:400], Z_tr, steps=30, batch_size=64, device=device)
    assert m_ebt["n_params"] <= m_ar["n_params"] and m_ebt["n_params"] <= m_bi["n_params"], (
        f"Unfair param budget: EBT={m_ebt['n_params']} vs AR={m_ar['n_params']}, Bi={m_bi['n_params']}"
    )
    print(
        f"  [PASS] Param budgets fair: EBT={m_ebt['n_params']:,} <= Bi-JEPA={m_bi['n_params']:,}, AR={m_ar['n_params']:,}"
    )
    # Smoke inference check on T4 (2-3 blockers, OOD length)
    r_ebt = evaluate_planner("EBT", ebt, ds["T4_OOD_MultiForbid"][:16], Z_te, Z_tr, ebt_k=5, ebt_restarts=4)
    print(f"  [PASS] EBT smoke plan on T4: {r_ebt}")
    print("[SMOKE] ALL CHECKS PASSED!")


def run_full(device: str) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    t_all = time.perf_counter()
    ds = build_datasets(seed=2026)

    print("\n================ 1. FROZEN GOOD-VIEW BYTE ENCODER (`SIGReg + Cov=I + InfoNCE`) ================")
    _, Z_train, Z_test, enc_m = train_and_freeze_encoder(d_latent=64, steps=600, seed=2026, device=device)
    print(f"  [ENC] {enc_m}")
    # Use held-out Russian compositional paraphrases (test view 1) for test queries!
    # Check alignment accuracy of Z_test against Z_train
    test_align = float((torch.argmax(Z_test @ Z_train.T, dim=-1) == torch.arange(N_STATES, device=device)).float().mean().item() * 100.0)
    print(f"  [ENC] Z_test -> Z_train alignment R@1 = {test_align:.1f}% (0% graph info leaked into Enc!)")

    print("\n================ 2. TRAINING MATCHED PLANNERS OVER FROZEN ENCODER ================")
    ar, meta_ar = train_ar(ds["train"], Z_train, steps=2500, batch_size=128, seed=2026, device=device)
    bi, meta_bi = train_bijepa(ds["train"], Z_train, steps=2500, batch_size=128, seed=2026, device=device)
    ebt, meta_ebt = train_ebt_jepa(ds["train"], Z_train, steps=2500, batch_size=128, train_gd_steps=3, seed=2026, device=device)

    print(
        f"\n  [PARAMS] AR={meta_ar['n_params']:,} ({meta_ar['train_s']}s) | "
        f"Bi-JEPA={meta_bi['n_params']:,} ({meta_bi['train_s']}s) | "
        f"EBT-JEPA={meta_ebt['n_params']:,} ({meta_ebt['train_s']}s)"
    )

    print("\n================ 3. 4-SPLIT SHOWDOWN (HELD-OUT PARAPHRASE EMBEDDINGS) ================")
    splits = ["T1_ID_Basic", "T2_Fork_Bimodal", "T3_OOD_Long", "T4_OOD_MultiForbid"]
    table: dict[str, dict[str, Any]] = {}
    for sp in splits:
        print(f"\n--- {sp} (n={len(ds[sp])}) ---")
        r_ar = evaluate_planner("AR", ar, ds[sp], Z_test, Z_train)
        r_bi = evaluate_planner("Bi-JEPA", bi, ds[sp], Z_test, Z_train)
        r_ebt_1 = evaluate_planner("EBT (K=20, M=1)", ebt, ds[sp], Z_test, Z_train, ebt_k=20, ebt_restarts=1)
        r_ebt_16 = evaluate_planner("EBT (K=25, M=16)", ebt, ds[sp], Z_test, Z_train, ebt_k=25, ebt_restarts=16)
        table[sp] = {"AR": r_ar, "Bi-JEPA": r_bi, "EBT_M1": r_ebt_1, "EBT_M16": r_ebt_16}
        for r in (r_ar, r_bi, r_ebt_1, r_ebt_16):
            print(
                f"  {r['model']:18s} | ExactValid={r['exact_valid_pct']:5.1f}% (Simple={r['exact_simple_pct']:5.1f}%) | "
                f"EdgeAcc={r['edge_acc_pct']:5.1f}% | ForbAvoid={r['forb_avoid_pct']:5.1f}% | {r['ms_per_plan']:5.2f} ms/plan"
            )

    print("\n================ 4. SYSTEM-2 COMPUTE SCALING LAW (`K = 1 -> 3 -> 8 -> 20 -> 40`) ================")
    k_curve: dict[str, list[dict[str, Any]]] = {"M1": [], "M16": []}
    for m_tag, m_val in (("M1", 1), ("M16", 16)):
        print(f"\n  [Restarts M={m_val}]")
        for k_val in (1, 3, 8, 20, 40):
            r_t2 = evaluate_planner(f"EBT_K{k_val}_M{m_val}", ebt, ds["T2_Fork_Bimodal"], Z_test, Z_train, ebt_k=k_val, ebt_restarts=m_val)
            r_t3 = evaluate_planner(f"EBT_K{k_val}_M{m_val}", ebt, ds["T3_OOD_Long"], Z_test, Z_train, ebt_k=k_val, ebt_restarts=m_val)
            r_t4 = evaluate_planner(f"EBT_K{k_val}_M{m_val}", ebt, ds["T4_OOD_MultiForbid"], Z_test, Z_train, ebt_k=k_val, ebt_restarts=m_val)
            pt = {
                "K": k_val,
                "M": m_val,
                "T2_Fork": r_t2["exact_valid_pct"],
                "T3_OOD_Long": r_t3["exact_valid_pct"],
                "T4_MultiForb": r_t4["exact_valid_pct"],
                "ms_per_plan": r_t3["ms_per_plan"],
            }
            k_curve[m_tag].append(pt)
            print(
                f"    K={k_val:2d} | T2_Fork={pt['T2_Fork']:5.1f}% | T3_OOD_Long={pt['T3_OOD_Long']:5.1f}% | "
                f"T4_MultiForb={pt['T4_MultiForb']:5.1f}% | {pt['ms_per_plan']:5.2f} ms/plan"
            )

    out_path = RESULTS_DIR / "phase1_ebt_jepa_results.json"
    out_path.write_text(
        json.dumps(
            {
                "encoder": {**enc_m, "z_test_to_train_r1_pct": round(test_align, 1)},
                "train_meta": {"AR": meta_ar, "Bi-JEPA": meta_bi, "EBT-JEPA": meta_ebt},
                "splits": table,
                "k_scaling": k_curve,
                "elapsed_s": round(time.perf_counter() - t_all, 1),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\n[DONE] Saved {out_path} ({time.perf_counter() - t_all:.1f}s)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--full", action="store_true")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    if args.smoke:
        run_smoke(args.device)
    elif args.full:
        run_full(args.device)
    else:
        run_smoke(args.device)
        run_full(args.device)


if __name__ == "__main__":
    main()
