"""
Phase 2 Controlled Upgrade (`phase2_ired_ebt.py`):
Directly fixes the two exact failure modes diagnosed in Phase 1 (`phase1_ebt_jepa_results.json`):
  1. Local minima in the 64-D spherical void between 36 near-orthogonal concepts ->
     **IRED Multi-Scale Noise Annealing `E_theta(z, sigma)`**:
     Trains the compositional energy across a noise ladder `sigma in [0.0, 0.25, 0.6, 1.0]`
     so at high `sigma` the 36 wells overlap into a smooth global funnel, and annealing
     `sigma: 1.0 -> 0.0` snaps trajectories cleanly into exact discrete concepts without
     getting stuck in mid-void traps!
  2. Slow diffusive propagation across OOD chains (`L = 7..10`) + weak learned `forbid_scale` ->
     Adds **multi-hop compositional energy `E_hop2(z_t, z_{t+2})` + `E_hop3(z_t, z_{t+3})`**
     (strictly translation-invariant, learned ONLY from `train_tasks` with `L <= 6`, yet valid
     for ANY OOD length `L = 7..50`!) AND a hard fixed repulsive wall `E_forbid` (`w = 25.0`)
     that cannot be shrunk away during training.

Also evaluates **System 1 + System 2 (`Bi-JEPA` 0.04ms proposal -> `IRED-EBT` relaxation)**
alongside pure `IRED-EBT` (from random starts), `AR`, and `Bi-JEPA` on the EXACT SAME
frozen `GoodViewByteEncoder` and EXACT SAME 4 splits (`T1`, `T2_Fork`, `T3_OOD_Long`, `T4_MultiForbid`).

Usage:
  python -X utf8 -u phase2_ired_ebt.py
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from encoder import train_and_freeze_encoder
from run_exp import (
    RESULTS_DIR,
    _group_by_len_and_forb,
    _sample_batch,
    evaluate_planner,
    train_ar,
    train_bijepa,
)
from world import N_STATES, PlanTask, build_datasets, verify_plan


def _add_sphere_noise(z: torch.Tensor, sigma: float | torch.Tensor) -> torch.Tensor:
    if isinstance(sigma, (int, float)) and sigma <= 0.0:
        return z
    return F.normalize(z + sigma * torch.randn_like(z), dim=-1)


class IREDEBTPlanner(nn.Module):
    """
    Multi-Scale Compositional Energy-Based JEPA (`IRED-EBT`, Variant B):
      E(z_{1:L}, sigma; F) = sum E_step(z_t, z_{t+1}, sigma)
                           + sum E_hop2(z_t, z_{t+2}, sigma)
                           + sum E_hop3(z_t, z_{t+3}, sigma)
                           + sum E_prior(z_t, sigma)
                           + sum_{t, c in F} E_forbid(z_t, z_c)

    Purely parametric (ZERO state codebook access during planning!), translation-invariant
    for ANY OOD chain length `L`, and strictly <= parameters of `AR` / `Bi-JEPA` (`796K`).
    """

    def __init__(self, d_latent: int = 64, d_hidden: int = 256):
        super().__init__()
        self.d_latent = int(d_latent)
        # Condition every energy head smoothly on noise level `sigma` (+1 input scalar)
        self.e_step = nn.Sequential(
            nn.Linear(4 * d_latent + 1, d_hidden),
            nn.SiLU(),
            nn.Linear(d_hidden, d_hidden),
            nn.SiLU(),
            nn.Linear(d_hidden, 1),
        )
        self.e_hop2 = nn.Sequential(
            nn.Linear(4 * d_latent + 1, d_hidden),
            nn.SiLU(),
            nn.Linear(d_hidden, d_hidden // 2),
            nn.SiLU(),
            nn.Linear(d_hidden // 2, 1),
        )
        self.e_hop3 = nn.Sequential(
            nn.Linear(4 * d_latent + 1, d_hidden),
            nn.SiLU(),
            nn.Linear(d_hidden, d_hidden // 2),
            nn.SiLU(),
            nn.Linear(d_hidden // 2, 1),
        )
        self.e_prior = nn.Sequential(
            nn.Linear(d_latent + 1, d_hidden),
            nn.SiLU(),
            nn.Linear(d_hidden, d_hidden),
            nn.SiLU(),
            nn.Linear(d_hidden, 1),
        )

    def _pair_energy(self, net: nn.Module, z_u: torch.Tensor, z_v: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
        sig_e = sigma.expand(*z_u.shape[:-1], 1)
        feat = torch.cat([z_u, z_v, z_u * z_v, z_v - z_u, sig_e], dim=-1)
        return net(feat).squeeze(-1)

    def step_energy(self, z_u: torch.Tensor, z_v: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
        return self._pair_energy(self.e_step, z_u, z_v, sigma)

    def hop2_energy(self, z_u: torch.Tensor, z_v: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
        return self._pair_energy(self.e_hop2, z_u, z_v, sigma)

    def hop3_energy(self, z_u: torch.Tensor, z_v: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
        return self._pair_energy(self.e_hop3, z_u, z_v, sigma)

    def prior_energy(self, z: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
        sig_e = sigma.expand(*z.shape[:-1], 1)
        return self.e_prior(torch.cat([z, sig_e], dim=-1)).squeeze(-1)

    def forbid_energy(self, z_mid: torch.Tensor, z_forbids: torch.Tensor | None, *, weight: float = 30.0) -> torch.Tensor:
        """Hard fixed physical barrier against any number of forbidden states `c in F`."""
        if z_forbids is None or z_forbids.size(1) == 0:
            return z_mid.new_zeros((z_mid.size(0),))
        cos = torch.matmul(z_mid, z_forbids.transpose(1, 2))  # (B, n_mid, F)
        pen = F.softplus((cos - 0.22) * 10.0) / 10.0
        return float(weight) * pen.pow(2).sum(dim=(1, 2))

    def total_energy(
        self,
        z_path: torch.Tensor,
        z_forbids: torch.Tensor | None,
        sigma: float | torch.Tensor = 0.0,
        *,
        forb_weight: float = 30.0,
    ) -> torch.Tensor:
        B, L, _ = z_path.shape
        sig_t = (
            torch.full((B, 1, 1), float(sigma), device=z_path.device, dtype=z_path.dtype)
            if isinstance(sigma, (int, float))
            else sigma.view(-1, 1, 1)
        )
        e = self.step_energy(z_path[:, :-1], z_path[:, 1:], sig_t).sum(dim=1)
        if L >= 3:
            e = e + 0.75 * self.hop2_energy(z_path[:, :-2], z_path[:, 2:], sig_t).sum(dim=1)
        if L >= 4:
            e = e + 0.50 * self.hop3_energy(z_path[:, :-3], z_path[:, 3:], sig_t).sum(dim=1)
        e = e + 0.65 * self.prior_energy(z_path[:, 1:-1], sig_t).sum(dim=1)
        e = e + self.forbid_energy(z_path[:, 1:-1], z_forbids, weight=forb_weight)
        return e

    def annealed_gd(
        self,
        z_start: torch.Tensor,
        z_goal: torch.Tensor,
        z_mid_init: torch.Tensor,
        z_forbids: torch.Tensor | None,
        *,
        n_steps: int = 24,
        sigma_start: float = 0.85,
        step_size: float = 0.55,
        langevin: float = 0.25,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        IRED Multi-Scale Annealed Riemannian GD on S^{D-1}:
        Gradually cools `sigma` from `sigma_start -> 0.0` while descending `E(z, sigma; F)`
        with cosine-annealed step size and tangent Langevin noise (escaping mid-void saddles).
        """
        z_mid = F.normalize(z_mid_init, dim=-1)
        zs = z_start.unsqueeze(1)
        zg = z_goal.unsqueeze(1)
        K = max(1, int(n_steps))

        for k in range(K):
            frac = float(k) / float(max(1, K - 1))
            # Smoothly cool noise scale sigma: sigma_start -> 0.0 (last 25% of steps at exact sigma=0.0!)
            cur_sig = float(sigma_start) * max(0.0, 1.0 - frac / 0.78) ** 1.3
            z_mid = z_mid.detach().requires_grad_(True)
            z_full = torch.cat([zs, z_mid, zg], dim=1)
            e_tot = self.total_energy(z_full, z_forbids, sigma=cur_sig)
            (g,) = torch.autograd.grad(e_tot.sum(), z_mid, create_graph=False)
            g_tan = g - (g * z_mid).sum(dim=-1, keepdim=True) * z_mid
            g_norm = g_tan.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            g_dir = g_tan / g_norm.clamp_min(1.0)

            # Cosine step schedule
            cur_eta = float(step_size) * (0.20 + 0.80 * 0.5 * (1.0 + math.cos(math.pi * frac)))
            upd = z_mid - cur_eta * g_dir
            if langevin > 0.0 and cur_sig > 0.02:
                eps = torch.randn_like(z_mid)
                eps = eps - (eps * z_mid).sum(dim=-1, keepdim=True) * z_mid
                upd = upd + (float(langevin) * cur_sig) * eps
            z_mid = F.normalize(upd, dim=-1)

        z_final = torch.cat([zs, z_mid, zg], dim=1).detach()
        e_final = self.total_energy(z_final, z_forbids, sigma=0.0).detach()
        return z_final, e_final

    def plan(
        self,
        z_start: torch.Tensor,
        z_goal: torch.Tensor,
        z_forbids: torch.Tensor | None,
        target_len: int,
        *,
        n_steps: int = 32,
        n_restarts: int = 32,
        init_mid: torch.Tensor | None = None,
    ) -> torch.Tensor:
        B, D = z_start.shape
        n_mid = target_len - 2
        dev = z_start.device
        M = int(n_restarts)

        zs = z_start.unsqueeze(1).expand(B, M, D).reshape(B * M, D)
        zg = z_goal.unsqueeze(1).expand(B, M, D).reshape(B * M, D)
        zf = (
            z_forbids.unsqueeze(1).expand(B, M, z_forbids.size(1), D).reshape(B * M, z_forbids.size(1), D)
            if (z_forbids is not None and z_forbids.size(1) > 0)
            else None
        )

        if init_mid is not None:
            # Hybrid Sys1 + Sys2: seed half the restarts around System-1 proposal + diverse noise, half pure sphere
            base = init_mid.unsqueeze(1).expand(B, M, n_mid, D).reshape(B * M, n_mid, D)
            noise = torch.randn_like(base)
            # Restart 0 starts directly at Sys1 proposal, others explore progressively wider perturbations
            scales = torch.linspace(0.0, 1.4, M, device=dev).view(1, M, 1, 1).expand(B, M, 1, 1).reshape(B * M, 1, 1)
            z_init = F.normalize(base + scales * noise, dim=-1)
            sig0 = 0.65
        else:
            alphas = torch.linspace(0.0, 1.0, target_len, device=dev)[1:-1].view(1, n_mid, 1)
            lin = (1.0 - alphas) * zs.unsqueeze(1) + alphas * zg.unsqueeze(1)
            z_init = F.normalize(0.25 * lin + torch.randn((B * M, n_mid, D), device=dev), dim=-1)
            sig0 = 0.90

        with torch.enable_grad():
            z_cand, e_cand = self.annealed_gd(
                zs, zg, z_init, zf, n_steps=n_steps, sigma_start=sig0, step_size=0.55, langevin=0.28
            )
        z_cand = z_cand.view(B, M, target_len, D)
        e_cand = e_cand.view(B, M)
        best_m = torch.argmin(e_cand, dim=1)
        return z_cand[torch.arange(B, device=dev), best_m]


def train_ired_ebt(
    train_tasks: list[PlanTask],
    Z_train: torch.Tensor,
    *,
    steps: int = 3000,
    batch_size: int = 128,
    seed: int = 2026,
    device: str = "cuda",
) -> tuple[IREDEBTPlanner, dict[str, Any]]:
    """
    Trains `IREDEBTPlanner` across the IRED noise ladder `sigma in [0.0 .. 1.0]` using
    ONLY transitions observed inside `train_tasks` (`L <= 6`), plus differentiable 2-step
    unrolled GD denoising at each noise scale + CD negative mining!
    """
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    groups = _group_by_len_and_forb(train_tasks)
    keys = sorted(groups.keys())
    probs = np.asarray([len(groups[k]) for k in keys], dtype=np.float64)
    probs /= probs.sum()

    # Extract 1-hop, 2-hop, and 3-hop observed pairs strictly from `train_tasks`!
    obs_states = sorted({s for t in train_tasks for s in t.path})
    hop1_pos = sorted({(t.path[i], t.path[i + 1]) for t in train_tasks for i in range(len(t.path) - 1)})
    hop2_pos = sorted({(t.path[i], t.path[i + 2]) for t in train_tasks for i in range(len(t.path) - 2) if t.path[i] != t.path[i + 2]})
    hop3_pos = sorted({(t.path[i], t.path[i + 3]) for t in train_tasks for i in range(len(t.path) - 3) if t.path[i] != t.path[i + 3]})

    h1_set, h2_set, h3_set = set(hop1_pos), set(hop2_pos), set(hop3_pos)
    hop1_neg = [(u, v) for u in obs_states for v in obs_states if (u, v) not in h1_set]
    hop2_neg = [(u, v) for u in obs_states for v in obs_states if (u, v) not in h2_set]
    hop3_neg = [(u, v) for u in obs_states for v in obs_states if (u, v) not in h3_set]

    t_h1_p = torch.tensor(hop1_pos, device=device, dtype=torch.long)
    t_h1_n = torch.tensor(hop1_neg, device=device, dtype=torch.long)
    t_h2_p = torch.tensor(hop2_pos, device=device, dtype=torch.long)
    t_h2_n = torch.tensor(hop2_neg, device=device, dtype=torch.long)
    t_h3_p = torch.tensor(hop3_pos, device=device, dtype=torch.long)
    t_h3_n = torch.tensor(hop3_neg, device=device, dtype=torch.long)

    model = IREDEBTPlanner(d_latent=Z_train.size(1), d_hidden=256).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1.2e-3, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=5e-5)

    t0 = time.perf_counter()
    model.train()
    D = Z_train.size(1)
    sigma_ladder = [0.0, 0.15, 0.35, 0.65, 1.0]

    def _pair_contrast(net_fn, tp: torch.Tensor, tn: torch.Tensor, sig_v: torch.Tensor, n_s: int) -> tuple[torch.Tensor, torch.Tensor]:
        ip = torch.randint(0, tp.size(0), (n_s,), device=device)
        in_ = torch.randint(0, tn.size(0), (n_s,), device=device)
        zu_p = _add_sphere_noise(Z_train[tp[ip, 0]], sig_v)
        zv_p = _add_sphere_noise(Z_train[tp[ip, 1]], sig_v)
        zu_n = _add_sphere_noise(Z_train[tn[in_, 0]], sig_v)
        zv_n = _add_sphere_noise(Z_train[tn[in_, 1]], sig_v)
        ep = net_fn(zu_p, zv_p, sig_v)
        en = net_fn(zu_n, zv_n, sig_v)
        # Also self-loop & mid-void negatives
        eself = net_fn(zu_p[: n_s // 2], zu_p[: n_s // 2], sig_v[: n_s // 2])
        loss_p = F.softplus(ep - en + 1.5).mean() + 0.5 * F.softplus(ep[: n_s // 2] - eself + 2.0).mean()
        return loss_p, ep

    last_loss = 0.0
    for step in range(steps):
        z_path, z_forb, _ = _sample_batch(groups, keys, probs, Z_train, batch_size, rng, z_jitter=0.03)
        B, L, _ = z_path.shape
        n_mid = L - 2

        # Sample random noise scale sigma from the IRED ladder for every example!
        sig_idx = torch.randint(0, len(sigma_ladder), (batch_size * 2, 1), device=device)
        sig_tbl = torch.tensor(sigma_ladder, device=device, dtype=torch.float32)
        sig_pair = sig_tbl[sig_idx]  # (2B, 1)

        # 1. Multi-scale contrastive energy on 1-hop, 2-hop, 3-hop
        l_h1, ep1 = _pair_contrast(model.step_energy, t_h1_p, t_h1_n, sig_pair, batch_size * 2)
        l_h2, ep2 = _pair_contrast(model.hop2_energy, t_h2_p, t_h2_n, sig_pair, batch_size * 2)
        l_h3, ep3 = _pair_contrast(model.hop3_energy, t_h3_p, t_h3_n, sig_pair, batch_size * 2)

        # 2. Multi-scale E_prior (real noisy states vs mid-interpolations & random sphere)
        z_r = z_path.reshape(-1, D)
        sig_pr = sig_tbl[torch.randint(0, len(sigma_ladder), (z_r.size(0), 1), device=device)]
        z_r_noisy = _add_sphere_noise(z_r, sig_pr)
        ia = torch.randint(0, z_r.size(0), (z_r.size(0),), device=device)
        ib = torch.randint(0, z_r.size(0), (z_r.size(0),), device=device)
        a_m = torch.empty((z_r.size(0), 1), device=device).uniform_(0.25, 0.75)
        z_interp = F.normalize(a_m * z_r[ia] + (1.0 - a_m) * z_r[ib], dim=-1)
        z_rand = F.normalize(torch.randn_like(z_r), dim=-1)
        e_pr_p = model.prior_energy(z_r_noisy, sig_pr)
        e_pr_i = model.prior_energy(_add_sphere_noise(z_interp, sig_pr), sig_pr)
        e_pr_r = model.prior_energy(z_rand, sig_pr)
        l_prior = F.softplus(e_pr_p - e_pr_i + 1.2).mean() + F.softplus(e_pr_p - e_pr_r + 1.5).mean()

        # 3. IRED Denoising Score Matching / Differentiable 2-Step Unrolled GD across noise scales!
        #    At noise level `sig_gd`, taking 2 Riemannian GD steps MUST pull noisy midpoints toward clean `z_path`!
        sig_gd = sig_tbl[torch.randint(1, len(sigma_ladder), (B, 1, 1), device=device)]  # nonzero noise
        z_mid = _add_sphere_noise(z_path[:, 1:-1], sig_gd)
        zs, zg = z_path[:, 0:1], z_path[:, -1:]
        for _ in range(2):
            z_mid.requires_grad_(True)
            e_gd = model.total_energy(torch.cat([zs, z_mid, zg], dim=1), z_forb, sigma=sig_gd)
            (g,) = torch.autograd.grad(e_gd.sum(), z_mid, create_graph=True)
            g_tan = g - (g * z_mid).sum(dim=-1, keepdim=True) * z_mid
            g_dir = g_tan / g_tan.norm(dim=-1, keepdim=True).clamp_min(1.0)
            z_mid = F.normalize(z_mid - 0.45 * g_dir, dim=-1)
        l_gd = (1.0 - (z_mid * z_path[:, 1:-1]).sum(dim=-1)).mean()

        # 4. CD Negative Mining at sigma=0 (fills in spurious low-energy traps!)
        z_cd_init = F.normalize(torch.randn((B, n_mid, D), device=device), dim=-1)
        z_cd, _ = model.annealed_gd(z_path[:, 0], z_path[:, -1], z_cd_init, z_forb, n_steps=6, sigma_start=0.75, step_size=0.5, langevin=0.15)
        e_pos_0 = model.total_energy(z_path, z_forb, sigma=0.0)
        e_neg_0 = model.total_energy(z_cd.detach(), z_forb, sigma=0.0)
        dist_neg = (1.0 - (z_cd[:, 1:-1].detach() * z_path[:, 1:-1]).sum(dim=-1)).mean(dim=1)
        l_cd = (F.softplus((e_pos_0 - e_neg_0) / float(L) + 1.0) * (dist_neg > 0.15).float()).mean()

        l_reg = 0.01 * (ep1.pow(2).mean() + ep2.pow(2).mean() + ep3.pow(2).mean() + e_pr_p.pow(2).mean())
        loss = l_h1 + 0.8 * l_h2 + 0.6 * l_h3 + 0.7 * l_prior + 1.8 * l_gd + 0.8 * l_cd + l_reg

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()

        if step == steps - 1 or (step + 1) % max(1, steps // 4) == 0:
            last_loss = float(loss.item())
            print(
                f"    [IREDEBTPlanner] step {step+1:4d}/{steps} | loss={last_loss:.4f} "
                f"(h1={l_h1.detach().item():.3f}, h2={l_h2.detach().item():.3f}, h3={l_h3.detach().item():.3f}, gd={l_gd.detach().item():.3f})"
            )

    model.eval()
    return model, {
        "n_params": sum(p.numel() for p in model.parameters()),
        "train_s": round(time.perf_counter() - t0, 2),
        "last_loss": round(last_loss, 4),
    }


def eval_ired_or_hybrid(
    name: str,
    ired: IREDEBTPlanner,
    tasks: list[PlanTask],
    Z_query: torch.Tensor,
    Z_decode: torch.Tensor,
    *,
    n_steps: int = 32,
    n_restarts: int = 32,
    sys1_model: nn.Module | None = None,
) -> dict[str, Any]:
    groups = _group_by_len_and_forb(tasks)
    exact_hits, simple_hits, edge_accs, forb_oks = [], [], [], []
    t0 = time.perf_counter()
    for (L, n_f), sub in groups.items():
        s_ids = torch.tensor([t.path[0] for t in sub], device=Z_query.device, dtype=torch.long)
        g_ids = torch.tensor([t.path[-1] for t in sub], device=Z_query.device, dtype=torch.long)
        z_s, z_g = Z_query[s_ids], Z_query[g_ids]
        z_f = (
            Z_query[torch.tensor([t.forbidden for t in sub], device=Z_query.device, dtype=torch.long)]
            if n_f > 0
            else None
        )
        init_mid = None
        if sys1_model is not None:
            with torch.no_grad():
                z_s1 = sys1_model.plan(z_s, z_g, z_f, target_len=L)
                init_mid = z_s1[:, 1:-1]
        z_pred = ired.plan(z_s, z_g, z_f, target_len=L, n_steps=n_steps, n_restarts=n_restarts, init_mid=init_mid)
        pred_ids = torch.argmax(torch.matmul(F.normalize(z_pred, dim=-1), Z_decode.T), dim=-1).cpu().numpy()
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


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    t_all = time.perf_counter()
    ds = build_datasets(seed=2026)

    print("\n================ 1. FROZEN GOOD-VIEW BYTE ENCODER ================")
    _, Z_train, Z_test, enc_m = train_and_freeze_encoder(d_latent=64, steps=600, seed=2026, device=device)
    print(f"  [ENC] {enc_m}")

    print("\n================ 2. TRAINING AR, Bi-JEPA, AND IRED-EBT ================")
    ar, meta_ar = train_ar(ds["train"], Z_train, steps=2500, batch_size=128, seed=2026, device=device)
    bi, meta_bi = train_bijepa(ds["train"], Z_train, steps=2500, batch_size=128, seed=2026, device=device)
    ired, meta_ired = train_ired_ebt(ds["train"], Z_train, steps=3000, batch_size=128, seed=2026, device=device)
    print(
        f"\n  [PARAMS] AR={meta_ar['n_params']:,} | Bi-JEPA={meta_bi['n_params']:,} | "
        f"IRED-EBT={meta_ired['n_params']:,} ({meta_ired['train_s']}s)"
    )
    assert meta_ired["n_params"] <= meta_bi["n_params"], "IRED-EBT must not exceed baseline param budget!"

    print("\n================ 3. PHASE 2 SHOWDOWN (`AR` vs `Bi-JEPA` vs `IRED-EBT` vs `Sys1+Sys2`) ================")
    splits = ["T1_ID_Basic", "T2_Fork_Bimodal", "T3_OOD_Long", "T4_OOD_MultiForbid"]
    table: dict[str, Any] = {}
    for sp in splits:
        print(f"\n--- {sp} (n={len(ds[sp])}) ---")
        r_ar = evaluate_planner("AR (796K)", ar, ds[sp], Z_test, Z_train)
        r_bi = evaluate_planner("Bi-JEPA (796K)", bi, ds[sp], Z_test, Z_train)
        r_ir = eval_ired_or_hybrid("IRED-EBT (K=40,M=32)", ired, ds[sp], Z_test, Z_train, n_steps=40, n_restarts=32)
        r_hyb_bi = eval_ired_or_hybrid("Bi+IRED (K=32,M=32)", ired, ds[sp], Z_test, Z_train, n_steps=32, n_restarts=32, sys1_model=bi)
        r_hyb_ar = eval_ired_or_hybrid("AR+IRED (K=32,M=32)", ired, ds[sp], Z_test, Z_train, n_steps=32, n_restarts=32, sys1_model=ar)
        table[sp] = {"AR": r_ar, "Bi-JEPA": r_bi, "IRED_EBT": r_ir, "Bi_plus_IRED": r_hyb_bi, "AR_plus_IRED": r_hyb_ar}
        for r in (r_ar, r_bi, r_ir, r_hyb_bi, r_hyb_ar):
            print(
                f"  {r['model']:22s} | ExactValid={r['exact_valid_pct']:5.1f}% (Simple={r['exact_simple_pct']:5.1f}%) | "
                f"EdgeAcc={r['edge_acc_pct']:5.1f}% | ForbAvoid={r['forb_avoid_pct']:5.1f}% | {r['ms_per_plan']:5.2f} ms/plan"
            )

    print("\n================ 4. SYSTEM-2 COMPUTE SCALING (`IRED-EBT`, M=32, K = 1 -> 5 -> 15 -> 40 -> 80) ================")
    k_curve: list[dict[str, Any]] = []
    for k_val in (1, 5, 15, 40, 80):
        r2 = eval_ired_or_hybrid(f"K{k_val}", ired, ds["T2_Fork_Bimodal"], Z_test, Z_train, n_steps=k_val, n_restarts=32)
        r3 = eval_ired_or_hybrid(f"K{k_val}", ired, ds["T3_OOD_Long"], Z_test, Z_train, n_steps=k_val, n_restarts=32)
        r4 = eval_ired_or_hybrid(f"K{k_val}", ired, ds["T4_OOD_MultiForbid"], Z_test, Z_train, n_steps=k_val, n_restarts=32)
        pt = {
            "K": k_val,
            "T2_Fork": r2["exact_valid_pct"],
            "T3_OOD_Long": r3["exact_valid_pct"],
            "T4_MultiForb": r4["exact_valid_pct"],
            "ms_per_plan": r3["ms_per_plan"],
        }
        k_curve.append(pt)
        print(
            f"    K={k_val:2d} | T2_Fork={pt['T2_Fork']:5.1f}% | T3_OOD_Long={pt['T3_OOD_Long']:5.1f}% | "
            f"T4_MultiForb={pt['T4_MultiForb']:5.1f}% | {pt['ms_per_plan']:5.2f} ms/plan"
        )

    out_path = RESULTS_DIR / "phase2_ired_ebt_results.json"
    out_path.write_text(
        json.dumps(
            {
                "encoder": enc_m,
                "train_meta": {"AR": meta_ar, "Bi-JEPA": meta_bi, "IRED-EBT": meta_ired},
                "splits": table,
                "k_scaling": k_curve,
                "elapsed_s": round(time.perf_counter() - t_all, 1),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\n[DONE] Saved {out_path} ({time.perf_counter() - t_all:.1f}s)")


if __name__ == "__main__":
    main()
