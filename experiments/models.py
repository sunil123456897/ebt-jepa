"""
Three Matched Latent-Space Planners over Frozen `GoodViewByteEncoder` (`models.py`):

  1. `ARPlanner`      : Unidirectional causal Transformer (`[start, goal, forbid..., SEP] -> z_2..z_{L-1}`).
  2. `BiJEPAPlanner`  : Bidirectional 1-step Transformer (`[start, MASK..., goal, SEP, forbid...] -> z_2..z_{L-1}`).
                        Sees BOTH endpoints and all forbidden tokens in 1 pass (honest strong baseline!).
  3. `EBTJEPAPlanner` : Compositional Energy-Based JEPA (`E_step + E_triple + E_prior + sum E_forbid`)
                        trained with contrastive energy shaping + differentiable Riemannian GD through
                        `K=3` unrolled steps (`create_graph=True`) + CD negative mining.
                        ZERO access to the state codebook during planning (`E_prior` is purely parametric).
                        Has <= parameters than BOTH `ARPlanner` and `BiJEPAPlanner`!
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def sinusoidal_pos_emb(length: int, d_model: int, device: torch.device) -> torch.Tensor:
    """Length-extrapolating sinusoidal positional encoding `(1, length, d_model)`."""
    pos = torch.arange(length, device=device, dtype=torch.float32).unsqueeze(1)
    div = torch.exp(torch.arange(0, d_model, 2, device=device, dtype=torch.float32) * (-math.log(10000.0) / d_model))
    pe = torch.zeros((length, d_model), device=device, dtype=torch.float32)
    pe[:, 0::2] = torch.sin(pos * div)
    pe[:, 1::2] = torch.cos(pos * div)
    return pe.unsqueeze(0)


# ---------------------------------------------------------------------------
# 1. Baseline 1: Unidirectional Autoregressive Latent Planner (`ARPlanner`)
# ---------------------------------------------------------------------------

class ARPlanner(nn.Module):
    """Causal Transformer generating `z_2 .. z_{L-1}` left-to-right conditioned on start, goal, forbidden."""

    def __init__(self, d_latent: int = 64, d_model: int = 160, n_layers: int = 3, n_heads: int = 4):
        super().__init__()
        self.d_latent = int(d_latent)
        self.d_model = int(d_model)
        self.in_proj = nn.Linear(d_latent, d_model)
        self.role_emb = nn.Embedding(5, d_model)  # 0=start, 1=goal, 2=forbid, 3=sep, 4=step
        self.sep_tok = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.no_forb_tok = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 3,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.tr = nn.TransformerEncoder(layer, num_layers=n_layers, enable_nested_tensor=False)
        self.out_norm = nn.LayerNorm(d_model)
        self.out_head = nn.Linear(d_model, d_latent, bias=False)

    def _build_prefix(self, z_start: torch.Tensor, z_goal: torch.Tensor, z_forbids: torch.Tensor | None) -> torch.Tensor:
        B = z_start.size(0)
        dev = z_start.device
        r0 = self.role_emb(torch.tensor(0, device=dev)).view(1, 1, -1)
        r1 = self.role_emb(torch.tensor(1, device=dev)).view(1, 1, -1)
        r2 = self.role_emb(torch.tensor(2, device=dev)).view(1, 1, -1)
        r3 = self.role_emb(torch.tensor(3, device=dev)).view(1, 1, -1)

        s_tok = self.in_proj(z_start).unsqueeze(1) + r0
        g_tok = self.in_proj(z_goal).unsqueeze(1) + r1
        if z_forbids is not None and z_forbids.size(1) > 0:
            f_tok = self.in_proj(z_forbids) + r2
        else:
            f_tok = self.no_forb_tok.expand(B, 1, -1) + r2
        sep = self.sep_tok.expand(B, 1, -1) + r3
        return torch.cat([s_tok, g_tok, f_tok, sep], dim=1)

    def forward_train(
        self,
        z_path: torch.Tensor,         # (B, L, D)
        z_forbids: torch.Tensor | None,  # (B, F, D) or None
    ) -> torch.Tensor:
        """Teacher-forced causal prediction of `z_2 .. z_{L-1}` -> `(B, L-2, D)` unit vectors."""
        B, L, _ = z_path.shape
        dev = z_path.device
        pref = self._build_prefix(z_path[:, 0], z_path[:, -1], z_forbids)
        P = pref.size(1)
        # Input step tokens: z_1 .. z_{L-2} -> predict z_2 .. z_{L-1}
        r4 = self.role_emb(torch.tensor(4, device=dev)).view(1, 1, -1)
        step_in = self.in_proj(z_path[:, :-2]) + r4
        seq = torch.cat([pref, step_in], dim=1)
        S = seq.size(1)
        seq = seq + sinusoidal_pos_emb(S, self.d_model, dev)
        causal_mask = torch.triu(torch.ones((S, S), device=dev, dtype=torch.bool), diagonal=1)
        h = self.out_norm(self.tr(seq, mask=causal_mask))
        # Token at index `P + k` (which saw z_{k+1}) predicts z_{k+2} for k = 0..L-3
        pred = self.out_head(h[:, P : P + L - 2])
        return F.normalize(pred, dim=-1)

    @torch.no_grad()
    def plan(
        self,
        z_start: torch.Tensor,
        z_goal: torch.Tensor,
        z_forbids: torch.Tensor | None,
        target_len: int,
    ) -> torch.Tensor:
        """Autoregressively generates full trajectory `(B, target_len, D)`."""
        B = z_start.size(0)
        dev = z_start.device
        pref = self._build_prefix(z_start, z_goal, z_forbids)
        P = pref.size(1)
        r4 = self.role_emb(torch.tensor(4, device=dev)).view(1, 1, -1)

        gen: list[torch.Tensor] = [z_start]
        for step in range(target_len - 2):
            step_in = self.in_proj(torch.stack(gen, dim=1)) + r4
            seq = torch.cat([pref, step_in], dim=1)
            S = seq.size(1)
            seq = seq + sinusoidal_pos_emb(S, self.d_model, dev)
            causal_mask = torch.triu(torch.ones((S, S), device=dev, dtype=torch.bool), diagonal=1)
            h = self.out_norm(self.tr(seq, mask=causal_mask))
            z_next = F.normalize(self.out_head(h[:, P + step]), dim=-1)
            gen.append(z_next)
        gen.append(z_goal)
        return torch.stack(gen, dim=1)


# ---------------------------------------------------------------------------
# 2. Baseline 2: Bidirectional 1-Step JEPA (`BiJEPAPlanner`)
# ---------------------------------------------------------------------------

class BiJEPAPlanner(nn.Module):
    """
    Honest strong bidirectional baseline: sees BOTH `z_start`, `z_goal`, and all `z_forbids`
    simultaneously and predicts all intermediate latent states `z_2 .. z_{L-1}` in 1 forward pass.
    """

    def __init__(self, d_latent: int = 64, d_model: int = 160, n_layers: int = 3, n_heads: int = 4):
        super().__init__()
        self.d_latent = int(d_latent)
        self.d_model = int(d_model)
        self.in_proj = nn.Linear(d_latent, d_model)
        self.role_emb = nn.Embedding(4, d_model)  # 0=endpoint, 1=mask_slot, 2=forbid, 3=no_forb
        self.mask_tok = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.no_forb_tok = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 3,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.tr = nn.TransformerEncoder(layer, num_layers=n_layers, enable_nested_tensor=False)
        self.out_norm = nn.LayerNorm(d_model)
        self.out_head = nn.Linear(d_model, d_latent, bias=False)

    def forward_mid(
        self,
        z_start: torch.Tensor,
        z_goal: torch.Tensor,
        z_forbids: torch.Tensor | None,
        target_len: int,
    ) -> torch.Tensor:
        B = z_start.size(0)
        dev = z_start.device
        n_mid = target_len - 2
        r0 = self.role_emb(torch.tensor(0, device=dev)).view(1, 1, -1)
        r1 = self.role_emb(torch.tensor(1, device=dev)).view(1, 1, -1)
        r2 = self.role_emb(torch.tensor(2, device=dev)).view(1, 1, -1)
        r3 = self.role_emb(torch.tensor(3, device=dev)).view(1, 1, -1)

        s_tok = self.in_proj(z_start).unsqueeze(1) + r0
        m_tok = self.mask_tok.expand(B, n_mid, -1) + r1
        g_tok = self.in_proj(z_goal).unsqueeze(1) + r0
        path_tokens = torch.cat([s_tok, m_tok, g_tok], dim=1) + sinusoidal_pos_emb(target_len, self.d_model, dev)

        if z_forbids is not None and z_forbids.size(1) > 0:
            f_tok = self.in_proj(z_forbids) + r2
        else:
            f_tok = self.no_forb_tok.expand(B, 1, -1) + r3

        seq = torch.cat([path_tokens, f_tok], dim=1)
        h = self.out_norm(self.tr(seq))
        pred_mid = self.out_head(h[:, 1 : 1 + n_mid])
        return F.normalize(pred_mid, dim=-1)

    @torch.no_grad()
    def plan(
        self,
        z_start: torch.Tensor,
        z_goal: torch.Tensor,
        z_forbids: torch.Tensor | None,
        target_len: int,
    ) -> torch.Tensor:
        pred_mid = self.forward_mid(z_start, z_goal, z_forbids, target_len)
        return torch.cat([z_start.unsqueeze(1), pred_mid, z_goal.unsqueeze(1)], dim=1)


# ---------------------------------------------------------------------------
# 3. Proposed Core: Compositional Energy-Based JEPA (`EBTJEPAPlanner`)
# ---------------------------------------------------------------------------

class EBTJEPAPlanner(nn.Module):
    """
    Compositional Energy-Based JEPA Core (Variant A):
      E_total(z_{1:L}; F) = sum_{t=1}^{L-1} E_step(z_t, z_{t+1})
                          + sum_{t=2}^{L-1} E_triple(z_{t-1}, z_t, z_{t+1})
                          + sum_{t=2}^{L-1} E_prior(z_t)
                          + sum_{t=2}^{L-1} sum_{c in F} E_forbid(z_t, z_c)

    Key properties:
      - Smooth `SiLU` energy heads -> exact 2nd-order gradients (`create_graph=True`) for EBT training.
      - Strictly translation-invariant -> defined identically for ANY OOD length `L = 3..50+`.
      - Zero-shot constraint composition -> arbitrary number of blockers `c in F` simply sum.
      - Purely parametric `E_prior(z)` -> ZERO codebook leakage during planning!
    """

    def __init__(self, d_latent: int = 64, d_hidden: int = 256):
        super().__init__()
        self.d_latent = int(d_latent)
        # Pairwise transition energy E_step(z_u, z_v)
        self.e_step = nn.Sequential(
            nn.Linear(4 * d_latent, d_hidden),
            nn.SiLU(),
            nn.Linear(d_hidden, d_hidden),
            nn.SiLU(),
            nn.Linear(d_hidden, 1),
        )
        # 3-step coherence / anti-backtrack energy E_triple(z_{t-1}, z_t, z_{t+1})
        self.e_triple = nn.Sequential(
            nn.Linear(4 * d_latent, d_hidden),
            nn.SiLU(),
            nn.Linear(d_hidden, d_hidden // 2),
            nn.SiLU(),
            nn.Linear(d_hidden // 2, 1),
        )
        # Parametric manifold energy E_prior(z) (low on real concepts, high on interpolations/void)
        self.e_prior = nn.Sequential(
            nn.Linear(d_latent, d_hidden),
            nn.SiLU(),
            nn.Linear(d_hidden, d_hidden),
            nn.SiLU(),
            nn.Linear(d_hidden, 1),
        )
        # Learnable Riemannian step size & forbidden barrier weight (positive via softplus)
        self.log_step_size = nn.Parameter(torch.tensor(math.log(0.35)))
        self.forbid_scale = nn.Parameter(torch.tensor(6.0))

    def step_energy(self, z_u: torch.Tensor, z_v: torch.Tensor) -> torch.Tensor:
        feat = torch.cat([z_u, z_v, z_u * z_v, z_v - z_u], dim=-1)
        return self.e_step(feat).squeeze(-1)

    def triple_energy(self, z_prev: torch.Tensor, z_cur: torch.Tensor, z_next: torch.Tensor) -> torch.Tensor:
        feat = torch.cat([z_prev, z_cur, z_next, z_prev * z_next], dim=-1)
        return self.e_triple(feat).squeeze(-1)

    def prior_energy(self, z: torch.Tensor) -> torch.Tensor:
        return self.e_prior(z).squeeze(-1)

    def forbid_energy(self, z_mid: torch.Tensor, z_forbids: torch.Tensor | None) -> torch.Tensor:
        """
        Smooth repulsive barrier against any number of forbidden states `z_forbids: (B, F, D)`.
        Returns `(B,)` summed over `mid` steps and all forbidden concepts `c in F`.
        """
        if z_forbids is None or z_forbids.size(1) == 0:
            return z_mid.new_zeros((z_mid.size(0),))
        # cos_sim: (B, n_mid, F)
        cos = torch.matmul(z_mid, z_forbids.transpose(1, 2))
        # Smoothly activates whenever cos > 0.25 (zero gradient far away, sharp wall near forbidden state)
        pen = F.softplus((cos - 0.25) * 8.0) / 8.0
        w = F.softplus(self.forbid_scale)
        return w * pen.pow(2).sum(dim=(1, 2))

    def total_energy(self, z_path: torch.Tensor, z_forbids: torch.Tensor | None = None) -> torch.Tensor:
        """Computes scalar total energy `(B,)` for batch of trajectories `(B, L, D)`."""
        e_s = self.step_energy(z_path[:, :-1], z_path[:, 1:]).sum(dim=1)
        e_t = self.triple_energy(z_path[:, :-2], z_path[:, 1:-1], z_path[:, 2:]).sum(dim=1)
        e_p = self.prior_energy(z_path[:, 1:-1]).sum(dim=1)
        e_f = self.forbid_energy(z_path[:, 1:-1], z_forbids)
        return e_s + 0.5 * e_t + 0.5 * e_p + e_f

    def riemannian_gd(
        self,
        z_start: torch.Tensor,         # (B, D)
        z_goal: torch.Tensor,          # (B, D)
        z_mid_init: torch.Tensor,      # (B, n_mid, D)
        z_forbids: torch.Tensor | None,
        *,
        n_steps: int = 3,
        step_size: float | None = None,
        noise_scale: float = 0.0,
        create_graph: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Projected Riemannian gradient descent on the unit hypersphere S^{D-1} over `z_mid`
        holding endpoints `(z_start, z_goal)` clamped.
        """
        eta = self.log_step_size.exp().clamp(0.05, 1.5) if step_size is None else float(step_size)
        z_mid = F.normalize(z_mid_init, dim=-1)
        zs = z_start.unsqueeze(1)
        zg = z_goal.unsqueeze(1)

        for k in range(int(n_steps)):
            if not create_graph:
                z_mid = z_mid.detach().requires_grad_(True)
            else:
                z_mid.requires_grad_(True)
            z_full = torch.cat([zs, z_mid, zg], dim=1)
            e_tot = self.total_energy(z_full, z_forbids)
            (g,) = torch.autograd.grad(e_tot.sum(), z_mid, create_graph=create_graph)
            # Project gradient onto tangent space of unit sphere: g_tan = g - (g . z) z
            g_tan = g - (g * z_mid).sum(dim=-1, keepdim=True) * z_mid
            # Normalize per-token gradient gently to prevent exploding steps on steep walls
            g_norm = g_tan.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            g_dir = g_tan / g_norm.clamp_min(1.0)

            cur_eta = eta * (0.5 + 0.5 * math.cos(math.pi * float(k) / float(max(1, n_steps)))) if (not create_graph and n_steps > 3) else eta
            upd = z_mid - cur_eta * g_dir
            if noise_scale > 0.0 and k < n_steps - 2:
                # Annealed Langevin tangent noise to escape saddle points & symmetric midpoints
                anneal = 1.0 - float(k) / float(max(1, n_steps - 1))
                eps = torch.randn_like(z_mid)
                eps = eps - (eps * z_mid).sum(dim=-1, keepdim=True) * z_mid
                upd = upd + (noise_scale * anneal) * eps
            z_mid = F.normalize(upd, dim=-1)

        z_final = torch.cat([zs, z_mid, zg], dim=1)
        e_final = self.total_energy(z_final, z_forbids)
        return z_final, e_final

    def plan(
        self,
        z_start: torch.Tensor,         # (B, D)
        z_goal: torch.Tensor,          # (B, D)
        z_forbids: torch.Tensor | None,
        target_len: int,
        *,
        n_steps: int = 20,
        n_restarts: int = 16,
        noise_scale: float = 0.20,
        step_size: float = 0.45,
    ) -> torch.Tensor:
        """
        System-2 inference via parallel multi-restart Riemannian energy minimization:
        runs `n_restarts` trajectories in parallel on GPU and picks the minimum-energy plan.
        """
        B, D = z_start.shape
        n_mid = target_len - 2
        dev = z_start.device
        M = int(n_restarts)

        # Expand batch (B, ...) -> (B*M, ...)
        zs = z_start.unsqueeze(1).expand(B, M, D).reshape(B * M, D)
        zg = z_goal.unsqueeze(1).expand(B, M, D).reshape(B * M, D)
        zf = (
            z_forbids.unsqueeze(1).expand(B, M, z_forbids.size(1), D).reshape(B * M, z_forbids.size(1), D)
            if (z_forbids is not None and z_forbids.size(1) > 0)
            else None
        )

        # Initialize midpoints around linear interpolation + isotropic spherical noise (breaks symmetry!)
        alphas = torch.linspace(0.0, 1.0, target_len, device=dev)[1:-1].view(1, n_mid, 1)
        lin = (1.0 - alphas) * zs.unsqueeze(1) + alphas * zg.unsqueeze(1)
        z_init = F.normalize(0.35 * lin + torch.randn((B * M, n_mid, D), device=dev), dim=-1)

        with torch.enable_grad():
            z_cand, e_cand = self.riemannian_gd(
                zs,
                zg,
                z_init,
                zf,
                n_steps=n_steps,
                step_size=step_size,
                noise_scale=noise_scale,
                create_graph=False,
            )

        z_cand = z_cand.detach().view(B, M, target_len, D)
        e_cand = e_cand.detach().view(B, M)
        best_m = torch.argmin(e_cand, dim=1)  # (B,)
        out = z_cand[torch.arange(B, device=dev), best_m]
        return out
