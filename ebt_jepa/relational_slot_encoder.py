"""
Phase 15 — Brick 1 v2: Non-Autoregressive 2-ary Relational & Quantifier FOL Span Encoder
(`ebt_jepa/relational_slot_encoder.py`):

Upgrades Brick 1 (`ByteSpanVSAEncoder`) from unary Horn clauses to full **2-ary Relational
First-Order Logic (`P(x, y)`, `∀x`, `∃x`, `∀x ∀y`, `∃x ∃y`, `→`, `↔`, `∧`, `∨`, `⊕` XOR, `¬`)**
in a SINGLE parallel non-autoregressive pass (`~17M` params, `0%` LLM, `0` BPE, `0` generated
tokens, `100%` syntactically valid FOL output!).

Architecture:
  1. `ByteWordEncoder`: multi-scale UTF-8 Byte-CNN (`k=2, 3`, `d=384`) -> zero fixed vocabulary.
  2. `6`-layer Pre-LN Bidirectional Transformer Encoder (`d=384, h=6, d_ff=1536, max_words=96`).
  3. **Sentence-Level Formula Skeleton Heads:**
     - `quant_logits` (5): `NONE | ALL_X | EXISTS_X | ALL_XY | EXISTS_XY`
     - `imp_logits`   (3): `NONE | IMP | IFF`
     - `lhs_op_logits`(4): `AND | OR | XOR | NOT_AND`
     - `rhs_op_logits`(5): `AND | OR | XOR | NOT_AND | NOT_XOR`
  4. `2`-layer Parallel Cross-Attention Relational Slot Decoder (`K = 6` slots):
     - `slot_role_logits` (3): `INACTIVE | LHS | RHS`
     - `slot_pol_logits`  (1): `AFF | NEG`
     - `slot_arity_logits`(1): `UNARY P(a1) | BINARY P(a1, a2)`
     - `arg1_mode_logits` (3): `SPAN | VAR_X | VAR_Y`
     - `arg2_mode_logits` (4): `NONE | SPAN | VAR_X | VAR_Y`
     - Three bilinear word-span pointer masks: `pred_logits`, `arg1_logits`, `arg2_logits` `(B, K, L)`.
  5. **Deterministic AST Compiler (`decode_relational_batch_to_fol`):**
     Compiles predicted skeleton + span-copied tokens directly into clean, 100%-parseable 2-ary
     FOL formulas feeding `ebt_jepa.score_relational_fol_vsa` (zero LLM, zero syntax crashes!).
"""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from .slot_encoder import (
    ByteWordEncoder,
    _SlotDecoderLayer,
    _norm_morph_word,
    encode_word_bytes_batch,
    tokenize_words,
)

# Formula skeleton vocabularies
QUANT_NONE = 0
QUANT_ALL_X = 1
QUANT_EXISTS_X = 2
QUANT_ALL_XY = 3
QUANT_EXISTS_XY = 4
N_QUANT = 5

IMP_NONE = 0
IMP_ARROW = 1
IMP_IFF = 2
N_IMP = 3

OP_AND = 0
OP_OR = 1
OP_XOR = 2
OP_NOT_AND = 3
OP_NOT_XOR = 4
N_LHS_OP = 4
N_RHS_OP = 5

# Relational slot vocabularies (`K = 6`)
ROLE_INACTIVE = 0
ROLE_LHS = 1
ROLE_RHS = 2
N_ROLE = 3

ARG1_SPAN = 0
ARG1_VAR_X = 1
ARG1_VAR_Y = 2
N_ARG1_MODE = 3

ARG2_NONE = 0
ARG2_SPAN = 1
ARG2_VAR_X = 2
ARG2_VAR_Y = 3
N_ARG2_MODE = 4

N_REL_SLOTS = 6

_STOP_SPAN = {"the", "a", "an", "is", "are", "was", "were", "be", "been", "to", "of", "that", "who", "which", "and", "or", "either", "neither", "nor", "not", "no", "all", "every", "some", "if", "then", "also"}
_SYM_CLEAN_RE = re.compile(r"[^A-Za-z0-9\u0400-\u04FF_]+")


def sanitize_fol_symbol(words: list[str], *, fallback: str = "sym") -> str:
    """
    Converts copied English span words into a clean canonical FOL identifier that preserves
    OOD words (ASCII, Cyrillic, hyphenated crypto-IDs) while stripping purely syntactic articles
    so `score_relational_fol_vsa` (`split_camel_case` / `IntraWordByteJL`) unifies phrases cleanly!
    """
    cleaned: list[str] = []
    for w in words:
        wl = _norm_morph_word(w)
        wl = _SYM_CLEAN_RE.sub("_", wl).strip("_")
        if wl:
            cleaned.append(wl)
    # Drop leading/trailing stopwords if content words remain
    content = [w for w in cleaned if w not in _STOP_SPAN]
    use = content if content else cleaned
    if not use:
        return fallback
    sym = "_".join(use[:5])
    if not sym[0].isalpha() and sym[0] != "_":
        sym = "e_" + sym
    return sym


@dataclass
class RelationalSlotSpec:
    """Decoded 2-ary relational literal ready for FOL compilation."""

    role: int        # ROLE_LHS | ROLE_RHS
    pol: int         # 0=AFF, 1=NEG
    is_binary: bool
    pred: str
    arg1: str        # "x" | "y" | constant symbol
    arg2: str | None = None


def compile_slots_to_fol_string(
    quant_type: int,
    imp_type: int,
    lhs_op: int,
    rhs_op: int,
    slots: list[RelationalSlotSpec],
) -> str:
    """Deterministically compiles structured relational slots into a 100%-parseable 2-ary FOL string."""
    def _fmt_lit(sl: RelationalSlotSpec) -> str:
        pred = sl.pred if sl.pred else "Rel"
        # Capitalize first letter for FOL predicate convention (`Pred(a, b)`)
        pred_c = pred[0].upper() + pred[1:] if pred else "Rel"
        if sl.is_binary and sl.arg2:
            atom = f"{pred_c}({sl.arg1}, {sl.arg2})"
        else:
            atom = f"{pred_c}({sl.arg1})"
        return f"¬{atom}" if sl.pol == 1 else atom

    def _join_side(lits: list[RelationalSlotSpec], op_id: int) -> str:
        if not lits:
            return ""
        strs = [_fmt_lit(l) for l in lits]
        if len(strs) == 1:
            return strs[0]
        if op_id == OP_OR:
            return "(" + " ∨ ".join(strs) + ")"
        if op_id == OP_XOR:
            return "(" + " ⊕ ".join(strs) + ")"
        if op_id == OP_NOT_AND:
            return "¬(" + " ∧ ".join(strs) + ")"
        if op_id == OP_NOT_XOR:
            return "¬(" + " ⊕ ".join(strs) + ")"
        return "(" + " ∧ ".join(strs) + ")"

    lhs_lits = [s for s in slots if s.role == ROLE_LHS]
    rhs_lits = [s for s in slots if s.role == ROLE_RHS]

    # Graceful fallback if model predicted IMP but put all atoms on one side
    if imp_type != IMP_NONE and lhs_lits and rhs_lits:
        conn = "↔" if imp_type == IMP_IFF else "→"
        body = f"({_join_side(lhs_lits, lhs_op)} {conn} {_join_side(rhs_lits, rhs_op)})"
    else:
        all_lits = rhs_lits if rhs_lits else lhs_lits
        if not all_lits:
            return "Unknown(e0)"
        body = _join_side(all_lits, rhs_op if rhs_lits else lhs_op)

    # Check which variables actually appear in `body` so quantifiers are always well-scoped
    used_vars = {a for s in (lhs_lits + rhs_lits) for a in (s.arg1, s.arg2) if a in ("x", "y")}
    if quant_type == QUANT_ALL_XY and "x" in used_vars and "y" in used_vars:
        return f"∀x ∀y {body}"
    if quant_type == QUANT_EXISTS_XY and "x" in used_vars and "y" in used_vars:
        return f"∃x ∃y {body}"
    if quant_type in (QUANT_ALL_X, QUANT_ALL_XY) and "x" in used_vars:
        return f"∀x {body}"
    if quant_type in (QUANT_EXISTS_X, QUANT_EXISTS_XY) and "x" in used_vars:
        return f"∃x {body}"
    if "x" in used_vars:
        # Quantifier safety: bind free `x` universally if IMP, existentially otherwise
        return f"∀x {body}" if (imp_type != IMP_NONE and lhs_lits and rhs_lits) else f"∃x {body}"
    return body


class RelationalFOLSpanEncoder(nn.Module):
    """
    ~17.3M-parameter non-autoregressive 2-ary Relational FOL Span-Pointer Compiler
    (`0%` LLM, `0` BPE, `0` token generation).
    """

    def __init__(
        self,
        *,
        d_model: int = 384,
        n_heads: int = 6,
        n_enc_layers: int = 6,
        n_dec_layers: int = 2,
        d_ff: int = 1536,
        n_slots: int = N_REL_SLOTS,
        max_words: int = 96,
        dropout: float = 0.12,
    ):
        super().__init__()
        self.d_model = int(d_model)
        self.n_slots = int(n_slots)
        self.max_words = int(max_words)

        self.word_enc = ByteWordEncoder(d_model=d_model)
        self.pos_emb = nn.Embedding(max_words, d_model)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_ff,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=n_enc_layers, enable_nested_tensor=False)
        self.enc_norm = nn.LayerNorm(d_model)

        # Sentence-level formula skeleton heads over [mean_pool, max_pool] -> 2 * d_model
        self.skel_proj = nn.Sequential(
            nn.Linear(2 * d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.quant_head = nn.Linear(d_model, N_QUANT)
        self.imp_head = nn.Linear(d_model, N_IMP)
        self.lhs_op_head = nn.Linear(d_model, N_LHS_OP)
        self.rhs_op_head = nn.Linear(d_model, N_RHS_OP)

        # Parallel K=6 relational slot decoder
        self.slot_queries = nn.Parameter(torch.randn(1, n_slots, d_model) * 0.02)
        self.dec_layers = nn.ModuleList([_SlotDecoderLayer(d_model, n_heads, d_ff, dropout=dropout) for _ in range(n_dec_layers)])
        self.dec_norm = nn.LayerNorm(d_model)

        self.slot_role_head = nn.Linear(d_model, N_ROLE)
        self.slot_pol_head = nn.Linear(d_model, 1)
        self.slot_arity_head = nn.Linear(d_model, 1)
        self.arg1_mode_head = nn.Linear(d_model, N_ARG1_MODE)
        self.arg2_mode_head = nn.Linear(d_model, N_ARG2_MODE)

        # Three bilinear word-span pointer projections (predicate, arg1, arg2)
        self.pred_q = nn.Linear(d_model, d_model)
        self.pred_k = nn.Linear(d_model, d_model)
        self.arg1_q = nn.Linear(d_model, d_model)
        self.arg1_k = nn.Linear(d_model, d_model)
        self.arg2_q = nn.Linear(d_model, d_model)
        self.arg2_k = nn.Linear(d_model, d_model)

    def forward(self, byte_ids: torch.Tensor, word_mask: torch.Tensor) -> dict[str, torch.Tensor]:
        B, L, _ = byte_ids.shape
        pos = torch.arange(L, device=byte_ids.device).clamp(max=self.max_words - 1).unsqueeze(0).expand(B, L)
        x = self.word_enc(byte_ids) + self.pos_emb(pos)
        key_pad = ~word_mask
        h_enc = self.enc_norm(self.encoder(x, src_key_padding_mask=key_pad))  # (B, L, D)

        # Mean + max pool for global formula skeleton classification
        m_f = word_mask.float().unsqueeze(-1)
        h_mean = (h_enc * m_f).sum(dim=1) / m_f.sum(dim=1).clamp(min=1.0)
        h_max = h_enc.masked_fill(key_pad.unsqueeze(-1), -1e4).max(dim=1).values
        h_sent = self.skel_proj(torch.cat([h_mean, h_max], dim=-1))

        # Parallel K=6 relational slot decoding
        q = self.slot_queries.expand(B, -1, -1)
        for layer in self.dec_layers:
            q = layer(q, h_enc, key_pad)
        q = self.dec_norm(q)  # (B, K, D)

        scale = float(self.d_model) ** -0.5
        pred_logits = torch.matmul(self.pred_q(q), self.pred_k(h_enc).transpose(1, 2)) * scale
        arg1_logits = torch.matmul(self.arg1_q(q), self.arg1_k(h_enc).transpose(1, 2)) * scale
        arg2_logits = torch.matmul(self.arg2_q(q), self.arg2_k(h_enc).transpose(1, 2)) * scale
        pad_b = key_pad.unsqueeze(1)
        pred_logits = pred_logits.masked_fill(pad_b, -1e4)
        arg1_logits = arg1_logits.masked_fill(pad_b, -1e4)
        arg2_logits = arg2_logits.masked_fill(pad_b, -1e4)

        return {
            "quant_logits": self.quant_head(h_sent),                # (B, 5)
            "imp_logits": self.imp_head(h_sent),                    # (B, 3)
            "lhs_op_logits": self.lhs_op_head(h_sent),              # (B, 4)
            "rhs_op_logits": self.rhs_op_head(h_sent),              # (B, 5)
            "slot_role_logits": self.slot_role_head(q),             # (B, K, 3)
            "slot_pol_logits": self.slot_pol_head(q).squeeze(-1),   # (B, K)
            "slot_arity_logits": self.slot_arity_head(q).squeeze(-1),  # (B, K)
            "arg1_mode_logits": self.arg1_mode_head(q),             # (B, K, 3)
            "arg2_mode_logits": self.arg2_mode_head(q),             # (B, K, 4)
            "pred_logits": pred_logits,                             # (B, K, L)
            "arg1_logits": arg1_logits,                             # (B, K, L)
            "arg2_logits": arg2_logits,                             # (B, K, L)
        }


@torch.no_grad()
def decode_relational_from_outputs(
    out: dict[str, torch.Tensor],
    word_lists: list[list[str]],
    *,
    span_threshold: float = 0.45,
) -> list[str]:
    """
    Decode a precomputed `RelationalFOLSpanEncoder.forward` output dict into
    100%-parseable 2-ary FOL strings without running the encoder a second time.
    """
    if not word_lists:
        return []
    n_slots = int(out["slot_role_logits"].shape[1])
    quants = out["quant_logits"].argmax(dim=-1).cpu().tolist()
    imps = out["imp_logits"].argmax(dim=-1).cpu().tolist()
    lhs_ops = out["lhs_op_logits"].argmax(dim=-1).cpu().tolist()
    rhs_ops = out["rhs_op_logits"].argmax(dim=-1).cpu().tolist()

    roles = out["slot_role_logits"].argmax(dim=-1).cpu().tolist()
    pols = (torch.sigmoid(out["slot_pol_logits"]) >= 0.5).long().cpu().tolist()
    arities = (torch.sigmoid(out["slot_arity_logits"]) >= 0.5).bool().cpu().tolist()
    a1_modes = out["arg1_mode_logits"].argmax(dim=-1).cpu().tolist()
    a2_modes = out["arg2_mode_logits"].argmax(dim=-1).cpu().tolist()

    p_probs = torch.sigmoid(out["pred_logits"]).cpu()
    a1_probs = torch.sigmoid(out["arg1_logits"]).cpu()
    a2_probs = torch.sigmoid(out["arg2_logits"]).cpu()

    def _extract_span(ws: list[str], probs: torch.Tensor, fallback: str) -> str:
        L_s = len(ws)
        if L_s == 0:
            return fallback
        ps = probs[:L_s]
        sel = [i for i in range(L_s) if float(ps[i].item()) >= span_threshold]
        if not sel:
            sel = [int(torch.argmax(ps).item())]
        return sanitize_fol_symbol([ws[i] for i in sel], fallback=fallback)

    fols: list[str] = []
    for bi, ws in enumerate(word_lists):
        slots: list[RelationalSlotSpec] = []
        for k in range(n_slots):
            role = int(roles[bi][k])
            if role == ROLE_INACTIVE:
                continue
            pred_s = _extract_span(ws, p_probs[bi, k], fallback=f"rel{k}")
            m1 = int(a1_modes[bi][k])
            if m1 == ARG1_VAR_X:
                a1_s = "x"
            elif m1 == ARG1_VAR_Y:
                a1_s = "y"
            else:
                a1_s = _extract_span(ws, a1_probs[bi, k], fallback=f"e{k}")

            is_bin = bool(arities[bi][k])
            m2 = int(a2_modes[bi][k])
            a2_s: str | None = None
            if is_bin or m2 != ARG2_NONE:
                if m2 == ARG2_VAR_X:
                    a2_s = "x"
                elif m2 == ARG2_VAR_Y:
                    a2_s = "y"
                elif m2 == ARG2_SPAN:
                    a2_s = _extract_span(ws, a2_probs[bi, k], fallback=f"o{k}")
                elif is_bin:
                    a2_s = _extract_span(ws, a2_probs[bi, k], fallback=f"o{k}")
            slots.append(
                RelationalSlotSpec(
                    role=role,
                    pol=int(pols[bi][k]),
                    is_binary=(a2_s is not None),
                    pred=pred_s,
                    arg1=a1_s,
                    arg2=a2_s,
                )
            )
        fols.append(
            compile_slots_to_fol_string(
                int(quants[bi]),
                int(imps[bi]),
                int(lhs_ops[bi]),
                int(rhs_ops[bi]),
                slots,
            )
        )
    return fols


@torch.no_grad()
def decode_relational_batch_to_fol(
    encoder: RelationalFOLSpanEncoder,
    sentences: list[str],
    *,
    device: str | torch.device = "cpu",
    span_threshold: float = 0.45,
) -> list[str]:
    """
    Single parallel non-autoregressive pass converting raw English sentences directly into
    100%-parseable 2-ary FOL strings (`0` tokens generated, `0%` LLM!).
    """
    if not sentences:
        return []
    word_lists = [tokenize_words(s, max_words=encoder.max_words) for s in sentences]
    byte_ids, word_mask = encode_word_bytes_batch(
        word_lists, max_word_bytes=getattr(encoder, "max_word_bytes", 22), device=device
    )
    out = encoder(byte_ids, word_mask)
    return decode_relational_from_outputs(out, word_lists, span_threshold=span_threshold)
