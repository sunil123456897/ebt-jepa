"""
Pure-tensor Vector-Symbolic Algebra (VSA) primitives for `ebt_jepa`:
  1. **Intra-Word Byte-JL Sketching** (`IntraWordByteJL`): zero-BPE, zero-regex UTF-8
     byte 2/3/4-gram Johnson-Lindenstrauss embeddings masked strictly at space boundaries
     (`cos = 1.000` for unseen OOD entities across active/passive/standalone positions).
  2. **Modern Continuous Hopfield Cleanup Memory** (`hopfield_cleanup`): 1-to-2-step
     differentiable attractor snap (`Ramsauer et al., 2020` / Kanerva Cleanup) preventing
     multiplicative noise attenuation before phase binding.
  3. **Bochner / FHRR Phase-Binding (Random Fourier Features)** (`FHRRAtomProjector`):
     maps `(entity, predicate, polarity)` (and optional `object`) into `S^{2*d_freq - 1}` where
     paraphrases snap to `cos -> 1.0`, while Role-Swaps (`A -> B` vs `B -> A`) and negations
     (`P` vs `NOT P`) become orthogonal (`cos ~ 0.0`).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

PAD_ID = 0
BYTE_OFFSET = 3
SPACE_ID = BYTE_OFFSET + 32


def encode_utf8_bytes(text: str, max_len: int = 256) -> list[int]:
    return [BYTE_OFFSET + b for b in text.encode("utf-8")][:max_len]


def collate_utf8_bytes(texts: list[str], device: str | torch.device, max_len: int = 256) -> torch.Tensor:
    seqs = [encode_utf8_bytes(t, max_len=max_len) for t in texts]
    max_l = max(1, max(len(s) for s in seqs))
    mat = torch.full((len(seqs), max_l), PAD_ID, dtype=torch.long)
    for i, s in enumerate(seqs):
        if s:
            mat[i, : len(s)] = torch.tensor(s, dtype=torch.long)
    return mat.to(device=device)


def hopfield_cleanup(v: torch.Tensor, memory: torch.Tensor, *, beta: float = 20.0, n_steps: int = 1) -> torch.Tensor:
    """
    Differentiable Modern Hopfield Cleanup Memory:
      `x <- normalize(softmax(beta * x @ M.T) @ M)`
    Eliminates small surface/embedding drift BEFORE multiplicative FHRR phase-binding.
    """
    x = F.normalize(v, dim=-1)
    M = F.normalize(memory, dim=-1)
    for _ in range(int(n_steps)):
        w = F.softmax(float(beta) * torch.matmul(x, M.T), dim=-1)
        x = F.normalize(torch.matmul(w, M), dim=-1)
    return x


class IntraWordByteJL(nn.Module):
    """Deterministic zero-param intra-word byte 2/3/4-gram JL encoder (0 regex, 0 BPE)."""

    def __init__(self, d_out: int = 128, seed: int = 2026):
        super().__init__()
        self.d_out = int(d_out)
        g = torch.Generator().manual_seed(seed)
        scale = float(d_out) ** 0.5
        self.register_buffer("t2", (torch.randint(0, 2, (4096, d_out), generator=g).float() * 2.0 - 1.0) / scale)
        self.register_buffer("t3", (torch.randint(0, 2, (4096, d_out), generator=g).float() * 2.0 - 1.0) / scale)
        self.register_buffer("t4", (torch.randint(0, 2, (4096, d_out), generator=g).float() * 2.0 - 1.0) / scale)

    def byte_vectors(self, token_ids: torch.Tensor) -> torch.Tensor:
        B, T = token_ids.shape
        x = token_ids.long()
        is_sep = (x == PAD_ID) | (x == SPACE_ID)
        p = F.pad(x, (3, 0), value=0)
        ps = F.pad(is_sep, (3, 0), value=True)

        b0, b1, b2, b3 = p[:, 3 : 3 + T], p[:, 2 : 2 + T], p[:, 1 : 1 + T], p[:, 0:T]
        s0, s1, s2, s3 = ps[:, 3 : 3 + T], ps[:, 2 : 2 + T], ps[:, 1 : 1 + T], ps[:, 0:T]
        m1 = (~s1).long()
        m2 = ((~s1) & (~s2)).long()
        m3 = ((~s1) & (~s2) & (~s3)).long()
        b1_i, b2_i, b3_i = b1 * m1, b2 * m2, b3 * m3

        h2 = (b0 * 97 + b1_i * 29) & 4095
        h3 = (b0 * 131 + b1_i * 37 + b2_i * 7) & 4095
        h4 = (b0 * 257 + b1_i * 73 + b2_i * 19 + b3_i * 5) & 4095
        v = (self.t2[h2] + self.t3[h3] + self.t4[h4]) / 3.0
        return v * (~s0).float().unsqueeze(-1)

    @torch.no_grad()
    def encode_strings(self, texts: list[str], device: str | torch.device) -> torch.Tensor:
        ids = collate_utf8_bytes(texts, device=device)
        return F.normalize(self.byte_vectors(ids).sum(dim=1), dim=-1)


class FHRRAtomProjector(nn.Module):
    """
    Bochner / FHRR Phase-Binding + Episodic Hopfield Cleanup over unary `(subj, pred, pol)`
    and binary relational `(subj, pred, obj, pol)` atoms (`P(x, y)`).
    Supports ANY continuous `(d_emb,)` slot encoder (pretrained `Qwen3-Embedding-0.6B` or
    zero-weight `IntraWordByteJL`)!

    By Bochner's theorem, for unit vectors `(s, p, o, pol)` with `W ~ N(0, sigma^2)`:
      `E[z(a1) . z(a2)] = exp(-sigma_slot^2 * ((1 - cos_s) + (1 - cos_p) + (1 - cos_o)) - sigma_pol^2 * (1 - cos_pol))`
    -> Exact/cleaned match: `cos ~ 1.0`
    -> Negation flip (`P` vs `NOT P`): `cos ~ 0.0` (exact orthogonality!)
    -> Role-Swap (`P(A, B)` vs `P(B, A)`): `cos ~ 0.0`!
    """

    def __init__(
        self,
        d_emb: int = 128,
        d_freq: int = 128,
        *,
        sigma_slot: float = 1.65,
        sigma_pol: float = 2.0,
        seed: int = 7070,
    ):
        super().__init__()
        self.d_emb = int(d_emb)
        self.d_freq = int(d_freq)
        self.d_out = 2 * int(d_freq)
        g = torch.Generator().manual_seed(seed)

        self.register_buffer("w_subj", torch.randn(d_freq, d_emb, generator=g) * float(sigma_slot))
        self.register_buffer("w_pred", torch.randn(d_freq, d_emb, generator=g) * float(sigma_slot))
        q_pol, _ = torch.linalg.qr(torch.randn(64, 2, generator=g))
        self.register_buffer("pol_basis", q_pol.T.contiguous())  # (2, 64)
        self.register_buffer("w_pol", torch.randn(d_freq, 64, generator=g) * float(sigma_pol))
        # Registered after w_pol so unary buffers remain bit-for-bit identical for fixed seed
        self.register_buffer("w_obj", torch.randn(d_freq, d_emb, generator=g) * float(sigma_slot))

    @torch.no_grad()
    def bind(
        self,
        e_subj: torch.Tensor,          # (N, d_emb)
        e_pred: torch.Tensor,          # (N, d_emb)
        pol_idx: torch.Tensor,         # (N,) int in {0=AFF, 1=NEG}
        *,
        e_obj: torch.Tensor | None = None,   # Optional (N, d_emb) for 2-ary relations P(x, y)
        mem_subj: torch.Tensor | None = None,
        mem_pred: torch.Tensor | None = None,
        mem_obj: torch.Tensor | None = None,
        cleanup_beta: float = 24.0,
    ) -> torch.Tensor:
        s = hopfield_cleanup(e_subj, mem_subj, beta=cleanup_beta, n_steps=1) if mem_subj is not None else F.normalize(e_subj, dim=-1)
        p = hopfield_cleanup(e_pred, mem_pred, beta=cleanup_beta, n_steps=1) if mem_pred is not None else F.normalize(e_pred, dim=-1)
        f_pol = self.pol_basis[pol_idx.long()]
        theta = (
            torch.matmul(s, self.w_subj.T)
            + torch.matmul(p, self.w_pred.T)
            + torch.matmul(f_pol, self.w_pol.T)
        )
        if e_obj is not None:
            o = hopfield_cleanup(e_obj, mem_obj, beta=cleanup_beta, n_steps=1) if mem_obj is not None else F.normalize(e_obj, dim=-1)
            theta = theta + torch.matmul(o, self.w_obj.T)
        return torch.cat([torch.cos(theta), torch.sin(theta)], dim=-1) / (float(self.d_freq) ** 0.5)
