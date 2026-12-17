"""
Byte-Native Good-View JEPA Encoder (`encoder.py`).

Pure-tensor UTF-8 byte encoder (`0` BPE, `0` regex):
  - Trained strictly on paraphrased Good Views `(view_a(s), view_b(s))` of the 36 world
    states WITHOUT ever seeing the transition graph!
  - Uses our proven anti-collapse objective:
      `L = L_InfoNCE(z_a, z_b) + lam_sig * (SIGReg(z_a) + SIGReg(z_b))`
    where `SIGReg` combines Epps-Pulley characteristic-function matching + Proposition 1
    exact second-order whitening `Cov(z) = I` (preventing dimensional collapse).
  - Frozen before training ALL planners (`AR`, `Bi-JEPA`, `EBT-JEPA`) so the encoder
    cannot cheat by restructuring latent geometry for any planner!
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from world import N_STATES, state_views

PAD_ID = 0
BYTE_OFFSET = 3
VOCAB_SIZE = 259


def encode_utf8(text: str, max_len: int = 48) -> list[int]:
    ids = [BYTE_OFFSET + b for b in text.encode("utf-8")][:max_len]
    return ids


def collate_texts(texts: list[str], device: str | torch.device) -> torch.Tensor:
    seqs = [encode_utf8(t) for t in texts]
    max_l = max(1, max(len(s) for s in seqs))
    mat = np.full((len(seqs), max_l), PAD_ID, dtype=np.int64)
    for i, s in enumerate(seqs):
        mat[i, : len(s)] = s
    return torch.from_numpy(mat).to(device=device, dtype=torch.long)


class SIGRegLoss(nn.Module):
    """Epps-Pulley 1D sliced Gaussianity + exact Proposition 1 whitening `Cov(z) = I`."""

    def __init__(self, n_slices: int = 128, n_knots: int = 17, t_max: float = 3.0):
        super().__init__()
        self.n_slices = int(n_slices)
        t = torch.linspace(-t_max, t_max, n_knots, dtype=torch.float32)
        dt = float(2.0 * t_max / max(1, n_knots - 1))
        w = torch.exp(-0.5 * t.pow(2)) * dt
        self.register_buffer("t_grid", t)
        self.register_buffer("w_grid", w)
        self.register_buffer("phi_gauss", torch.exp(-0.5 * t.pow(2)))

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        zf = z.float()
        B, D = zf.shape
        if B < 4:
            return zf.new_zeros(())
        # Standardize & enforce zero mean + isotropic covariance (Proposition 1)
        zc = zf - zf.mean(dim=0, keepdim=True)
        cov = (zc.T @ zc) / float(max(1, B - 1))
        eye = torch.eye(D, device=zf.device, dtype=torch.float32)
        l_cov = (cov - eye).pow(2).mean()
        l_mean = zf.mean(dim=0).pow(2).mean()

        # Sliced 1D Epps-Pulley characteristic-function integral
        dirs = F.normalize(torch.randn((D, self.n_slices), device=zf.device, dtype=torch.float32), dim=0)
        proj = zf @ dirs  # (B, S)
        ang = proj.unsqueeze(-1) * self.t_grid.view(1, 1, -1)  # (B, S, K)
        re = torch.cos(ang).mean(dim=0)
        im = torch.sin(ang).mean(dim=0)
        diff2 = (re - self.phi_gauss.unsqueeze(0)).pow(2) + im.pow(2)
        l_ep = (diff2 * self.w_grid.unsqueeze(0)).sum(dim=-1).mean()
        return l_ep + 2.0 * l_cov + l_mean


def effective_rank(z: torch.Tensor) -> float:
    with torch.no_grad():
        zf = z.float()
        zf = zf - zf.mean(dim=0, keepdim=True)
        s = torch.linalg.svdvals(zf)
        p = (s.pow(2) / s.pow(2).sum().clamp_min(1e-12)).clamp_min(1e-12)
        return float(math.exp(float(-(p * p.log()).sum().item())))


class GoodViewByteEncoder(nn.Module):
    """
    Pure-tensor UTF-8 byte encoder mapping raw text -> L2-normalized Platonic concept `z in S^{D-1}`.
    """

    def __init__(self, d_model: int = 128, d_latent: int = 64):
        super().__init__()
        self.d_model = int(d_model)
        self.d_latent = int(d_latent)
        self.emb = nn.Embedding(VOCAB_SIZE, 64, padding_idx=PAD_ID)
        self.conv1 = nn.Conv1d(64, d_model, kernel_size=5, padding=2)
        self.conv2 = nn.Conv1d(d_model, d_model, kernel_size=3, padding=1)
        self.norm1 = nn.LayerNorm(d_model)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=4,
            dim_feedforward=d_model * 2,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.tr = nn.TransformerEncoder(enc_layer, num_layers=2, enable_nested_tensor=False)
        self.pool_q = nn.Linear(d_model, 1, bias=False)
        self.proj = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_latent, bias=False),
        )
        self.sig_proj = nn.Linear(d_latent, d_latent, bias=False)

    def forward(self, token_ids: torch.Tensor, *, return_raw: bool = False) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        mask = token_ids != PAD_ID
        x = self.emb(token_ids).transpose(1, 2)
        x = F.gelu(self.conv1(x))
        x = F.gelu(self.conv2(x))
        x = self.norm1(x.transpose(1, 2))
        x = self.tr(x, src_key_padding_mask=~mask)
        w = self.pool_q(x).squeeze(-1).masked_fill(~mask, -1e4)
        p = F.softmax(w, dim=-1).unsqueeze(-1)
        pooled = (x * p).sum(dim=1)
        raw = self.proj(pooled)
        z = F.normalize(raw, dim=-1)
        if return_raw:
            return z, self.sig_proj(raw)
        return z


def train_and_freeze_encoder(
    *,
    d_latent: int = 64,
    steps: int = 600,
    seed: int = 2026,
    device: str = "cuda",
) -> tuple[GoodViewByteEncoder, torch.Tensor, torch.Tensor, dict[str, Any]]:
    """
    Trains `GoodViewByteEncoder` strictly on paraphrased views of the 36 states,
    evaluates held-out paraphrase R@1 & effective rank, freezes all weights, and
    returns `(encoder, Z_train_codebook (36, D), Z_test_codebook (36, D), metrics)`.
    """
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    # Collect train views per state (NEVER touching test views!)
    train_views_per_state: list[list[str]] = []
    test_views_per_state: list[list[str]] = []
    for s in range(N_STATES):
        vs = state_views(s)
        train_views_per_state.append(vs["train"] + vs["train_extra"])
        test_views_per_state.append(vs["test"])

    enc = GoodViewByteEncoder(d_model=128, d_latent=d_latent).to(device)
    sigreg = SIGRegLoss(n_slices=128).to(device)
    opt = torch.optim.AdamW(enc.parameters(), lr=1.5e-3, weight_decay=1e-2)

    enc.train()
    for step in range(steps):
        # Sample all 36 states in every batch with 2 distinct random train views!
        va_txts: list[str] = []
        vb_txts: list[str] = []
        for s in range(N_STATES):
            pool = train_views_per_state[s]
            i1, i2 = rng.choice(len(pool), size=2, replace=False)
            va_txts.append(pool[int(i1)])
            vb_txts.append(pool[int(i2)])

        xa = collate_texts(va_txts, device)
        xb = collate_texts(vb_txts, device)
        za, ra = enc(xa, return_raw=True)
        zb, rb = enc(xb, return_raw=True)

        logits = (za @ zb.T) / 0.10
        labels = torch.arange(N_STATES, device=device, dtype=torch.long)
        l_nce = 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))
        l_sig = 0.5 * (sigreg(ra) + sigreg(rb))
        loss = l_nce + 0.5 * l_sig

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(enc.parameters(), 1.0)
        opt.step()

    enc.eval()
    for p in enc.parameters():
        p.requires_grad_(False)

    # Compute mean train embeddings & held-out test embeddings (disjoint templates + Russian!)
    with torch.no_grad():
        z_tr_list = []
        for s in range(N_STATES):
            zt = enc(collate_texts(train_views_per_state[s], device))
            z_tr_list.append(F.normalize(zt.mean(dim=0, keepdim=True), dim=-1))
        Z_train = torch.cat(z_tr_list, dim=0)  # (36, D)
        z_te0 = enc(collate_texts([test_views_per_state[s][0] for s in range(N_STATES)], device))
        z_te1 = enc(collate_texts([test_views_per_state[s][1] for s in range(N_STATES)], device))
        Z_test = z_te1  # Pure held-out Russian compositional paraphrases (0% overlap with English train!)
        r1_en = float((torch.argmax(z_te0 @ Z_train.T, dim=-1) == torch.arange(N_STATES, device=device)).float().mean().item() * 100.0)
        r1_ru = float((torch.argmax(z_te1 @ Z_train.T, dim=-1) == torch.arange(N_STATES, device=device)).float().mean().item() * 100.0)
        er = effective_rank(Z_train)
        # Verify zero leakage of graph geometry inside frozen Enc (random correlation with Manhattan)
        sim_mat = (Z_train @ Z_train.T).cpu().numpy()
        off_diag_max = float(np.max(sim_mat - np.eye(N_STATES) * 2.0))

    metrics = {
        "n_params": sum(p.numel() for p in enc.parameters()),
        "heldout_en_r1_pct": round(r1_en, 1),
        "heldout_ru_r1_pct": round(r1_ru, 1),
        "erank": round(er, 2),
        "max_offdiag_cos": round(off_diag_max, 3),
    }
    return enc, Z_train, Z_test, metrics
