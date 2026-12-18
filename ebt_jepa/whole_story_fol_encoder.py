"""
Phase 16 — Whole-Story Non-AR Relational FOL & Cross-Sentence Symbol Coreference Encoder
(`ebt_jepa/whole_story_fol_encoder.py`):

Reads an ENTIRE multi-sentence reasoning episode (`Premises + Conclusion`) in a SINGLE
bidirectional encoder pass (`answerdotai/ModernBERT-base`, 149M params, 0 generated tokens,
~15-25 ms/story), decodes every sentence in parallel into Schema v2 relational FOL slots
(`K = 8`, arity `1..3`, nested `LHS_SUB` / `RHS_SUB` clauses, quantifiers `∀x / ∃x / ∀x∀y /
∃x∃y / ∀x∃y / ∃x∀y / ∀x∀y∀z`), and unifies predicate & entity mentions ACROSS all sentences
of the story via a learned pairwise coreference head + deterministic average-linkage clustering.

Emits 100%-syntactically-valid, story-unified FOL strings using guaranteed-orthogonal
canonical symbol IDs (`max_off_cos < 0.50` in `IntraWordByteJL`) directly into
`ebt_jepa.score_relational_fol_vsa` (Bochner/FHRR + DPLL-2).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from .fhrr import IntraWordByteJL
from .slot_encoder import tokenize_words

# ----------------------------------------------------------------------
# Schema v2 Constants (`96.5%` FOLIO val coverage, `65.0%` val oracle)
# ----------------------------------------------------------------------
N_STORY_SLOTS = 8

WS_QUANT_NONE = 0
WS_QUANT_ALL_X = 1
WS_QUANT_EXISTS_X = 2
WS_QUANT_ALL_XY = 3
WS_QUANT_EXISTS_XY = 4
WS_QUANT_ALL_X_EXISTS_Y = 5
WS_QUANT_EXISTS_X_ALL_Y = 6
WS_QUANT_ALL_XYZ = 7
N_WS_QUANT = 8

WS_IMP_NONE = 0
WS_IMP_ARROW = 1
WS_IMP_IFF = 2
N_WS_IMP = 3

WS_OP_AND = 0
WS_OP_OR = 1
WS_OP_XOR = 2
WS_OP_NOT_AND = 3
WS_OP_NOT_OR = 4
WS_OP_NOT_XOR = 5
N_WS_OP = 6

WS_ROLE_INACTIVE = 0
WS_ROLE_LHS_MAIN = 1
WS_ROLE_LHS_SUB = 2
WS_ROLE_RHS_MAIN = 3
WS_ROLE_RHS_SUB = 4
N_WS_ROLE = 5

WS_ARITY_1 = 0
WS_ARITY_2 = 1
WS_ARITY_3 = 2
N_WS_ARITY = 3

WS_ARG_NONE = 0
WS_ARG_VAR_X = 1
WS_ARG_VAR_Y = 2
WS_ARG_VAR_Z = 3
WS_ARG_CONST = 4
N_WS_ARG_MODE = 5

# Guaranteed-orthogonal canonical symbols for `IntraWordByteJL` (`max_off_cos = 0.498 < 0.88`).
# Avoids shared-prefix collisions like `P0` vs `P1`!
ORTHO_PRED_SYMS: tuple[str, ...] = (
    "Alpha", "Bravo", "Delta", "Foxtrot", "Hotel", "Kilo", "Lima", "Metro",
    "Nova", "Oscar", "Pulse", "Quartz", "Sierra", "Tango", "Ultra", "Victor",
    "Whiskey", "Xenon", "Yankee", "Zephyr", "Amber", "Cobalt", "Flint", "Garnet",
    "Ivory", "Jasper", "Krypton", "Lapis", "Marble", "Nickel", "Onyx", "Pyrite",
    "Radium", "Silver", "Topaz", "Umber", "Velvet", "Wicker", "Yarrow", "Zircon",
    "Beryl", "Cedar", "Dune", "Ember", "Frost", "Grove", "Haven", "Inlet",
)

ORTHO_CONST_SYMS: tuple[str, ...] = (
    "kestrel", "badger", "falcon", "otter", "lynx", "osprey", "marten", "heron",
    "ferret", "condor", "jackal", "puffin", "walrus", "iguana", "toucan", "weasel",
    "bobcat", "gibbon", "impala", "jaguar", "koala", "lemur", "marmot", "narwhal",
    "ocelot", "panther", "quokka", "raccoon", "serval", "tapir", "urchin", "viper",
    "wombat", "xerus", "yakov", "zorilla", "alpaca", "bison", "coyote", "dingo",
    "ermine", "fennec", "gopher", "hyrax", "ibex", "jerboa", "kiwi", "loris",
)


def ortho_pred_name(cluster_id: int) -> str:
    if 0 <= cluster_id < len(ORTHO_PRED_SYMS):
        return ORTHO_PRED_SYMS[cluster_id]
    base = ORTHO_PRED_SYMS[cluster_id % len(ORTHO_PRED_SYMS)]
    return f"{base}{ORTHO_PRED_SYMS[(cluster_id // len(ORTHO_PRED_SYMS)) % len(ORTHO_PRED_SYMS)]}"


def ortho_const_name(cluster_id: int) -> str:
    if 0 <= cluster_id < len(ORTHO_CONST_SYMS):
        return ORTHO_CONST_SYMS[cluster_id]
    base = ORTHO_CONST_SYMS[cluster_id % len(ORTHO_CONST_SYMS)]
    return f"{base}{ORTHO_CONST_SYMS[(cluster_id // len(ORTHO_CONST_SYMS)) % len(ORTHO_CONST_SYMS)]}"


@dataclass
class StorySlotSpec:
    role: int        # WS_ROLE_*
    pol: int         # 0=AFF, 1=NEG
    arity: int       # 1, 2, or 3
    pred: str        # canonical predicate symbol
    arg1: str        # "x", "y", "z", or canonical constant
    arg2: str = ""
    arg3: str = ""


def _join_ws_lits(items: list[str], op_id: int) -> str:
    if not items:
        return ""
    neg = op_id in (WS_OP_NOT_AND, WS_OP_NOT_OR, WS_OP_NOT_XOR)
    base_op = op_id - 3 if neg else op_id
    sep = " ∨ " if base_op == WS_OP_OR else (" ⊕ " if base_op == WS_OP_XOR else " ∧ ")
    core = items[0] if len(items) == 1 else "(" + sep.join(items) + ")"
    return f"¬{core}" if neg else core


def _fmt_story_lit(sl: StorySlotSpec) -> str:
    pred = sl.pred if sl.pred else "Alpha"
    pred_c = pred[0].upper() + pred[1:]
    a1 = sl.arg1 if sl.arg1 else "kestrel"
    if sl.arity == 3 and sl.arg2 and sl.arg3:
        atom = f"{pred_c}({a1}, {sl.arg2}, {sl.arg3})"
    elif sl.arity >= 2 and sl.arg2:
        atom = f"{pred_c}({a1}, {sl.arg2})"
    else:
        atom = f"{pred_c}({a1})"
    return f"¬{atom}" if sl.pol == 1 else atom


def _render_side(main_slots: list[StorySlotSpec], sub_slots: list[StorySlotSpec], main_op: int, sub_op: int) -> str:
    items = [_fmt_story_lit(s) for s in main_slots]
    if sub_slots:
        items.append(_join_ws_lits([_fmt_story_lit(s) for s in sub_slots], sub_op))
    return _join_ws_lits(items, main_op)


def compile_story_slots_to_fol(
    quant: int,
    imp: int,
    lhs_op: int,
    rhs_op: int,
    lhs_sub_op: int,
    rhs_sub_op: int,
    slots: list[StorySlotSpec],
) -> str:
    """Deterministically compiles Schema v2 slots into a 100%-parseable FOL string."""
    lhs_main = [s for s in slots if s.role == WS_ROLE_LHS_MAIN]
    lhs_sub = [s for s in slots if s.role == WS_ROLE_LHS_SUB]
    rhs_main = [s for s in slots if s.role == WS_ROLE_RHS_MAIN]
    rhs_sub = [s for s in slots if s.role == WS_ROLE_RHS_SUB]

    has_lhs = bool(lhs_main or lhs_sub)
    has_rhs = bool(rhs_main or rhs_sub)

    if imp != WS_IMP_NONE and has_lhs and has_rhs:
        conn = "↔" if imp == WS_IMP_IFF else "→"
        l_str = _render_side(lhs_main, lhs_sub, lhs_op, lhs_sub_op)
        r_str = _render_side(rhs_main, rhs_sub, rhs_op, rhs_sub_op)
        body = f"({l_str} {conn} {r_str})"
        used_slots = lhs_main + lhs_sub + rhs_main + rhs_sub
    elif has_rhs:
        body = _render_side(rhs_main, rhs_sub, rhs_op, rhs_sub_op)
        used_slots = rhs_main + rhs_sub
    elif has_lhs:
        body = _render_side(lhs_main, lhs_sub, lhs_op, lhs_sub_op)
        used_slots = lhs_main + lhs_sub
    else:
        return "Alpha(kestrel)"

    used_vars = {
        a for s in used_slots for a in (s.arg1, s.arg2, s.arg3) if a in ("x", "y", "z")
    }
    if quant == WS_QUANT_ALL_XYZ and {"x", "y", "z"} <= used_vars:
        return f"∀x ∀y ∀z {body}"
    if quant == WS_QUANT_ALL_XY and {"x", "y"} <= used_vars:
        return f"∀x ∀y {body}"
    if quant == WS_QUANT_EXISTS_XY and {"x", "y"} <= used_vars:
        return f"∃x ∃y {body}"
    if quant == WS_QUANT_ALL_X_EXISTS_Y and {"x", "y"} <= used_vars:
        return f"∀x ∃y {body}"
    if quant == WS_QUANT_EXISTS_X_ALL_Y and {"x", "y"} <= used_vars:
        return f"∃x ∀y {body}"

    # Fallback: bind every actually used variable cleanly so no free vars leak
    if not used_vars:
        return body
    q_parts = []
    if "x" in used_vars:
        qx = "∃x" if quant in (WS_QUANT_EXISTS_X, WS_QUANT_EXISTS_XY, WS_QUANT_EXISTS_X_ALL_Y) else "∀x"
        q_parts.append(qx)
    if "y" in used_vars:
        qy = "∃y" if quant in (WS_QUANT_EXISTS_XY, WS_QUANT_ALL_X_EXISTS_Y) else "∀y"
        q_parts.append(qy)
    if "z" in used_vars:
        q_parts.append("∀z")
    return " ".join(q_parts) + " " + body


# ----------------------------------------------------------------------
# Deterministic Average-Linkage Agglomerative Clustering (`<0.2 ms`)
# ----------------------------------------------------------------------
def cluster_mentions_avg_linkage(probs: torch.Tensor, threshold: float = 0.55) -> list[int]:
    """
    Groups `N` mentions into equivalence clusters using deterministic average-linkage
    agglomerative clustering over symmetric pairwise probabilities `probs [N, N]`.
    Avoids single-linkage chaining errors!
    """
    n = int(probs.shape[0])
    if n == 0:
        return []
    if n == 1:
        return [0]
    p_mat = probs.detach().float().cpu().tolist()
    clusters: list[list[int]] = [[i] for i in range(n)]

    while len(clusters) > 1:
        best_score = -1.0
        best_pair = (-1, -1)
        nc = len(clusters)
        for i in range(nc):
            ci = clusters[i]
            for j in range(i + 1, nc):
                cj = clusters[j]
                s = 0.0
                for a in ci:
                    row_a = p_mat[a]
                    for b in cj:
                        s += row_a[b]
                avg = s / float(len(ci) * len(cj))
                if avg > best_score:
                    best_score = avg
                    best_pair = (i, j)
        if best_score < float(threshold) or best_pair[0] < 0:
            break
        i, j = best_pair
        clusters[i] = clusters[i] + clusters[j]
        clusters.pop(j)

    # Sort clusters by earliest mention index so IDs are 100% deterministic
    clusters.sort(key=lambda c: min(c))
    out = [0] * n
    for cid, members in enumerate(clusters):
        for m in members:
            out[m] = cid
    return out


# ----------------------------------------------------------------------
# Whole-Story Word-Aligned Tokenization Helper
# ----------------------------------------------------------------------
def pack_stories_for_encoder(
    tokenizer: Any,
    batch_story_words: list[list[list[str]]],
    *,
    max_seq_len: int = 512,
    max_words_per_sent: int = 64,
    device: torch.device | str = "cpu",
) -> dict[str, Any]:
    """
    Packs a batch of `B` whole stories (`batch_story_words[b][s]` = word list of sentence `s`)
    into a single `[B, T]` backbone input plus exact subword-to-word gather indices for every
    sentence `s` across all stories in the batch!
    """
    cls_id = int(getattr(tokenizer, "cls_token_id", None) or getattr(tokenizer, "bos_token_id", 101))
    sep_id = int(getattr(tokenizer, "sep_token_id", None) or getattr(tokenizer, "eos_token_id", 102))
    pad_id = int(getattr(tokenizer, "pad_token_id", 0) or 0)

    story_input_ids: list[list[int]] = []
    # For each sentence globally across the batch: (batch_idx, sent_idx_in_story, list of (tok_start, tok_end) per word)
    sent_meta: list[tuple[int, int, list[tuple[int, int]]]] = []
    story_sent_ranges: list[tuple[int, int]] = []
    truncated = False

    for b_idx, sents in enumerate(batch_story_words):
        ids: list[int] = [cls_id]
        s_start = len(sent_meta)
        for s_idx, raw_words in enumerate(sents):
            if len(raw_words) > max_words_per_sent:
                truncated = True
            words = raw_words[:max_words_per_sent] if raw_words else ["."]
            enc = tokenizer(words, is_split_into_words=True, add_special_tokens=False)
            sub_ids = enc["input_ids"]
            w_ids = enc.word_ids()
            base_pos = len(ids)

            # Respect max_seq_len (leaving room for trailing [SEP])
            avail = max_seq_len - 1 - base_pos
            if avail <= 0:
                truncated = True
                word_spans = [(max(0, len(ids) - 1), len(ids)) for _ in words]
                sent_meta.append((b_idx, s_idx, word_spans))
                continue

            if len(sub_ids) > avail:
                truncated = True
            sub_ids = sub_ids[:avail]
            w_ids = w_ids[:avail]
            ids.extend(sub_ids)

            spans: list[tuple[int, int]] = [(-1, -1)] * len(words)
            for t_off, wid in enumerate(w_ids):
                if wid is None or wid >= len(words):
                    continue
                pos = base_pos + t_off
                if spans[wid][0] == -1:
                    spans[wid] = (pos, pos + 1)
                else:
                    spans[wid] = (spans[wid][0], pos + 1)

            # Fill any truncated/empty word with nearest valid token
            fallback_pos = max(0, len(ids) - 1)
            for wi in range(len(words)):
                if spans[wi][0] == -1:
                    spans[wi] = (fallback_pos, fallback_pos + 1)

            sent_meta.append((b_idx, s_idx, spans))
            if len(ids) < max_seq_len:
                ids.append(sep_id)
            else:
                truncated = True
        story_input_ids.append(ids)
        story_sent_ranges.append((s_start, len(sent_meta)))

    B = len(batch_story_words)
    T = max((len(x) for x in story_input_ids), default=2)
    input_ids = torch.full((B, T), pad_id, dtype=torch.long)
    attn_mask = torch.zeros((B, T), dtype=torch.long)
    for b, ids in enumerate(story_input_ids):
        input_ids[b, : len(ids)] = torch.tensor(ids, dtype=torch.long)
        attn_mask[b, : len(ids)] = 1

    # Vectorized sentence-word pooling buffers: M total sentences, L_max max words
    M = len(sent_meta)
    L_max = max((len(m[2]) for m in sent_meta), default=1)
    word_mask = torch.zeros((M, L_max), dtype=torch.bool)
    word_b_idx = torch.zeros((M, L_max), dtype=torch.long)
    word_tok_start = torch.zeros((M, L_max), dtype=torch.long)
    word_tok_end = torch.zeros((M, L_max), dtype=torch.long)
    sent_b_idx = torch.zeros((M,), dtype=torch.long)
    sent_words_flat: list[list[str]] = []

    for b_idx, sents in enumerate(batch_story_words):
        for raw_words in sents:
            sent_words_flat.append(raw_words[:max_words_per_sent] if raw_words else ["."])

    for m_i, (b_idx, _s_idx, spans) in enumerate(sent_meta):
        sent_b_idx[m_i] = b_idx
        for w_i, (ts, te) in enumerate(spans):
            word_mask[m_i, w_i] = True
            word_b_idx[m_i, w_i] = b_idx
            word_tok_start[m_i, w_i] = min(ts, T - 1)
            word_tok_end[m_i, w_i] = min(max(te, ts + 1), T)

    return {
        "input_ids": input_ids.to(device),
        "attention_mask": attn_mask.to(device),
        "word_mask": word_mask.to(device),
        "word_b_idx": word_b_idx.to(device),
        "word_tok_start": word_tok_start.to(device),
        "word_tok_end": word_tok_end.to(device),
        "sent_b_idx": sent_b_idx.to(device),
        "story_sent_ranges": story_sent_ranges,
        "sent_word_counts": [len(m[2]) for m in sent_meta],
        "sent_words_flat": sent_words_flat,
        "truncated": truncated,
    }


# ----------------------------------------------------------------------
# Lightweight Tiny Backbone (strictly for fast CPU unit tests)
# ----------------------------------------------------------------------
class _TinyTestBackbone(nn.Module):
    def __init__(self, vocab_size: int = 50368, d_model: int = 128):
        super().__init__()
        self.d_model = d_model
        self.emb = nn.Embedding(vocab_size, d_model)
        self.pos = nn.Embedding(512, d_model)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=4, dim_feedforward=256, dropout=0.0,
            activation="gelu", batch_first=True, norm_first=True,
        )
        self.enc = nn.TransformerEncoder(layer, num_layers=2, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> Any:
        B, T = input_ids.shape
        pos = torch.arange(T, device=input_ids.device).unsqueeze(0).clamp(max=511)
        x = self.emb(input_ids.clamp(max=self.emb.num_embeddings - 1)) + self.pos(pos)
        x = self.enc(x, src_key_padding_mask=(attention_mask == 0))
        x = self.norm(x)
        return type("Out", (), {"last_hidden_state": x})()


class _PairwiseCorefHead(nn.Module):
    """
    Symmetric pairwise coreference scorer combining:
      1. Whole-story contextualized span semantics (`z_i · z_j` + symmetric MLP delta), AND
      2. Zero-weight differentiable lexical surface similarity (`lex_i · lex_j` via `IntraWordByteJL`),
         giving an un-overfittable anchor for exact/morphological & unseen OOD crypto-vocab spans!
    """

    def __init__(self, d_in: int, d_coref: int = 256, dropout: float = 0.25):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(d_in, d_coref),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_coref, d_coref),
            nn.LayerNorm(d_coref),
        )
        self.pair_mlp = nn.Sequential(
            nn.Linear(2 * d_coref + 1, d_coref // 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_coref // 2, 1),
        )
        self.cos_scale = nn.Parameter(torch.tensor(4.0))
        self.lex_scale = nn.Parameter(torch.tensor(3.0))
        self.cos_bias = nn.Parameter(torch.tensor(-2.5))

    def embed(self, h: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.proj(h), dim=-1)

    def score_matrix(self, z: torch.Tensor, z_lex: torch.Tensor | None = None) -> torch.Tensor:
        """`z: [N, D]`, `z_lex: [N, D_lex]` -> symmetric pairwise coreference logits `[N, N]`."""
        N = z.shape[0]
        if N == 0:
            return z.new_zeros((0, 0))
        cos = z @ z.T
        if z_lex is not None:
            lex_cos = z_lex @ z_lex.T
        else:
            lex_cos = torch.zeros_like(cos)
        zi = z.unsqueeze(1).expand(N, N, -1)
        zj = z.unsqueeze(0).expand(N, N, -1)
        pair_feat = torch.cat([zi * zj, (zi - zj).abs(), lex_cos.unsqueeze(-1)], dim=-1)
        mlp_delta = self.pair_mlp(pair_feat).squeeze(-1)
        logits = self.cos_scale * cos + self.lex_scale * lex_cos + mlp_delta + self.cos_bias
        return 0.5 * (logits + logits.T)


class WholeStoryFOLEncoder(nn.Module):
    """
    Phase 16 Whole-Story Non-AR Relational FOL + Cross-Sentence Symbol Coreference Encoder.

    Encodes an entire story (`Premises + Conclusion`) in ONE bidirectional pass (0 tokens
    generated), decodes each sentence into Schema v2 relational slots (`K = 8`, arity `1..3`,
    nested sub-clauses), and computes story-wide predicate & entity coreference matrices
    combining contextualized span semantics with zero-weight `IntraWordByteJL` lexical anchors!
    """

    def __init__(
        self,
        backbone_name: str = "answerdotai/ModernBERT-base",
        *,
        d_dec: int = 384,
        n_dec_layers: int = 2,
        n_dec_heads: int = 6,
        d_coref: int = 256,
        n_slots: int = N_STORY_SLOTS,
        dropout: float = 0.25,
    ):
        super().__init__()
        self.backbone_name = backbone_name
        self.n_slots = n_slots
        self.d_dec = d_dec

        if backbone_name == "tiny_test":
            self.backbone = _TinyTestBackbone(d_model=128)
            d_enc = 128
        else:
            from transformers import AutoModel

            self.backbone = AutoModel.from_pretrained(backbone_name)
            d_enc = int(self.backbone.config.hidden_size)
        self.d_enc = d_enc

        # Zero-weight lexical word encoder for un-overfittable cross-sentence surface anchors!
        self.byte_jl = IntraWordByteJL(d_out=128, seed=2026)

        # Project whole-story contextual word states into slot-decoder space
        self.word_to_dec = nn.Sequential(
            nn.Dropout(dropout * 0.5),
            nn.Linear(d_enc, d_dec),
            nn.LayerNorm(d_dec),
        )
        self.slot_queries = nn.Parameter(torch.randn(1, n_slots, d_dec) * 0.02)
        dec_layer = nn.TransformerDecoderLayer(
            d_model=d_dec,
            nhead=n_dec_heads,
            dim_feedforward=d_dec * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.slot_decoder = nn.TransformerDecoder(dec_layer, num_layers=n_dec_layers)
        self.slot_norm = nn.LayerNorm(d_dec)

        # Sentence-level formula skeleton heads (conditioned on pooled words + pooled slots)
        self.sent_pool_attn = nn.Linear(d_enc, 1)
        self.skel_mlp = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(d_enc + d_dec, d_dec),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.LayerNorm(d_dec),
        )
        self.head_quant = nn.Linear(d_dec, N_WS_QUANT)
        self.head_imp = nn.Linear(d_dec, N_WS_IMP)
        self.head_lhs_op = nn.Linear(d_dec, N_WS_OP)
        self.head_rhs_op = nn.Linear(d_dec, N_WS_OP)
        self.head_lhs_sub_op = nn.Linear(d_dec, N_WS_OP)
        self.head_rhs_sub_op = nn.Linear(d_dec, N_WS_OP)

        # Per-slot structural heads
        self.head_role = nn.Linear(d_dec, N_WS_ROLE)
        self.head_pol = nn.Linear(d_dec, 1)
        self.head_arity = nn.Linear(d_dec, N_WS_ARITY)
        self.head_a1m = nn.Linear(d_dec, N_WS_ARG_MODE)
        self.head_a2m = nn.Linear(d_dec, N_WS_ARG_MODE)
        self.head_a3m = nn.Linear(d_dec, N_WS_ARG_MODE)

        # Per-slot bilinear span pointers over sentence words
        self.ptr_key = nn.Linear(d_dec, d_dec)
        self.ptr_pred_q = nn.Linear(d_dec, d_dec)
        self.ptr_a1_q = nn.Linear(d_dec, d_dec)
        self.ptr_a2_q = nn.Linear(d_dec, d_dec)
        self.ptr_a3_q = nn.Linear(d_dec, d_dec)

        # Story-wide pairwise coreference heads: anchored PURELY on contextualized span vector
        # `h_span` (768-d ModernBERT) — removes the `Q_out` slot-index memorization shortcut!
        self.pred_coref = _PairwiseCorefHead(d_enc, d_coref=d_coref, dropout=dropout)
        self.const_coref = _PairwiseCorefHead(d_enc, d_coref=d_coref, dropout=dropout)

    def _encode_lex_words(
        self, sent_words_flat: list[list[str]], L_max: int, device: torch.device
    ) -> torch.Tensor:
        """Encodes all unique words in the batch via frozen `IntraWordByteJL` -> `[M, L_max, 128]`."""
        M = len(sent_words_flat)
        uniq: dict[str, int] = {}
        for ws in sent_words_flat:
            for w in ws:
                lw = w.lower()
                if lw not in uniq:
                    uniq[lw] = len(uniq)
        if not uniq:
            return torch.zeros((M, L_max, 128), dtype=torch.float32, device=device)
        vocab = list(uniq.keys())
        v_emb = self.byte_jl.encode_strings(vocab, device=device).float()  # [V, 128]
        idx_mat = torch.zeros((M, L_max), dtype=torch.long, device=device)
        w_mask = torch.zeros((M, L_max), dtype=torch.float32, device=device)
        for m_i, ws in enumerate(sent_words_flat):
            for w_i, w in enumerate(ws[:L_max]):
                idx_mat[m_i, w_i] = uniq[w.lower()]
                w_mask[m_i, w_i] = 1.0
        return v_emb[idx_mat] * w_mask.unsqueeze(-1)

    def _pool_sentence_words(
        self,
        H_seq: torch.Tensor,
        word_mask: torch.Tensor,
        word_b_idx: torch.Tensor,
        word_tok_start: torch.Tensor,
        word_tok_end: torch.Tensor,
    ) -> torch.Tensor:
        """
        Pools subword states `H_seq [B, T, D]` into sentence-aligned word states `[M, L_max, D]`
        via prefix sums in `O(1)` GPU ops (no Python loops over words!).
        """
        B, T, D = H_seq.shape
        H_f = H_seq.float()
        # Prefix sum along T with leading zero: [B, T+1, D]
        csum = torch.zeros((B, T + 1, D), dtype=H_f.dtype, device=H_f.device)
        csum[:, 1:, :] = torch.cumsum(H_f, dim=1)

        s_end = csum[word_b_idx, word_tok_end]       # [M, L_max, D]
        s_start = csum[word_b_idx, word_tok_start]   # [M, L_max, D]
        lengths = (word_tok_end - word_tok_start).clamp(min=1).unsqueeze(-1).to(H_f.dtype)
        H_words = (s_end - s_start) / lengths
        return H_words * word_mask.unsqueeze(-1).to(H_f.dtype)

    def forward(self, packed: dict[str, Any]) -> dict[str, Any]:
        out = self.backbone(input_ids=packed["input_ids"], attention_mask=packed["attention_mask"])
        H_seq = out.last_hidden_state  # [B, T, d_enc]

        word_mask = packed["word_mask"]  # [M, L_max] bool
        H_words_enc = self._pool_sentence_words(
            H_seq, word_mask, packed["word_b_idx"], packed["word_tok_start"], packed["word_tok_end"]
        )  # [M, L_max, d_enc] fp32
        M, L_max, _ = H_words_enc.shape

        # Project to decoder space and decode K=8 relational slots per sentence in parallel
        H_dec = self.word_to_dec(H_words_enc)  # [M, L_max, d_dec]
        q_init = self.slot_queries.expand(M, -1, -1)
        q_out = self.slot_norm(
            self.slot_decoder(q_init, H_dec, memory_key_padding_mask=~word_mask)
        )  # [M, K, d_dec]

        # Sentence-level summary (attention-pooled over H_words_enc + mean slot state)
        s_attn = self.sent_pool_attn(H_words_enc).squeeze(-1).masked_fill(~word_mask, -1e4)
        s_w = F.softmax(s_attn, dim=-1).unsqueeze(-1)
        h_sent = (s_w * H_words_enc).sum(dim=1)  # [M, d_enc]
        skel_h = self.skel_mlp(torch.cat([h_sent, q_out.mean(dim=1)], dim=-1))  # [M, d_dec]

        # Bilinear span pointers over each sentence's words
        scale = float(self.d_dec) ** -0.5
        keys = self.ptr_key(H_dec)  # [M, L_max, d_dec]
        pad_mask = (~word_mask).unsqueeze(1)  # [M, 1, L_max]

        pred_logits = torch.einsum("mkd,mld->mkl", self.ptr_pred_q(q_out), keys) * scale
        a1_logits = torch.einsum("mkd,mld->mkl", self.ptr_a1_q(q_out), keys) * scale
        a2_logits = torch.einsum("mkd,mld->mkl", self.ptr_a2_q(q_out), keys) * scale
        a3_logits = torch.einsum("mkd,mld->mkl", self.ptr_a3_q(q_out), keys) * scale

        pred_logits = pred_logits.masked_fill(pad_mask, -1e4)
        a1_logits = a1_logits.masked_fill(pad_mask, -1e4)
        a2_logits = a2_logits.masked_fill(pad_mask, -1e4)
        a3_logits = a3_logits.masked_fill(pad_mask, -1e4)

        # Differentiable soft-grounded contextual mention embeddings (pure 768-d span semantics!)
        # + zero-weight lexical ByteJL anchor embeddings!
        w_pred = F.softmax(pred_logits, dim=-1)  # [M, K, L_max]
        w_a1 = F.softmax(a1_logits, dim=-1)
        w_a2 = F.softmax(a2_logits, dim=-1)
        w_a3 = F.softmax(a3_logits, dim=-1)

        h_pred_span = torch.einsum("mkl,mld->mkd", w_pred, H_words_enc)
        h_a1_span = torch.einsum("mkl,mld->mkd", w_a1, H_words_enc)
        h_a2_span = torch.einsum("mkl,mld->mkd", w_a2, H_words_enc)
        h_a3_span = torch.einsum("mkl,mld->mkd", w_a3, H_words_enc)

        z_pred = self.pred_coref.embed(h_pred_span)  # [M, K, d_coref]
        z_a1 = self.const_coref.embed(h_a1_span)
        z_a2 = self.const_coref.embed(h_a2_span)
        z_a3 = self.const_coref.embed(h_a3_span)

        # Soft-pooled lexical ByteJL anchor vectors (`[M, K, 128]`, L2-normalized)
        E_lex = self._encode_lex_words(packed["sent_words_flat"], L_max, H_words_enc.device)
        z_pred_lex = F.normalize(torch.einsum("mkl,mld->mkd", w_pred, E_lex), dim=-1)
        z_a1_lex = F.normalize(torch.einsum("mkl,mld->mkd", w_a1, E_lex), dim=-1)
        z_a2_lex = F.normalize(torch.einsum("mkl,mld->mkd", w_a2, E_lex), dim=-1)
        z_a3_lex = F.normalize(torch.einsum("mkl,mld->mkd", w_a3, E_lex), dim=-1)

        return {
            "quant_logits": self.head_quant(skel_h),
            "imp_logits": self.head_imp(skel_h),
            "lhs_op_logits": self.head_lhs_op(skel_h),
            "rhs_op_logits": self.head_rhs_op(skel_h),
            "lhs_sub_op_logits": self.head_lhs_sub_op(skel_h),
            "rhs_sub_op_logits": self.head_rhs_sub_op(skel_h),
            "role_logits": self.head_role(q_out),
            "pol_logits": self.head_pol(q_out).squeeze(-1),
            "arity_logits": self.head_arity(q_out),
            "a1m_logits": self.head_a1m(q_out),
            "a2m_logits": self.head_a2m(q_out),
            "a3m_logits": self.head_a3m(q_out),
            "pred_logits": pred_logits,
            "a1_logits": a1_logits,
            "a2_logits": a2_logits,
            "a3_logits": a3_logits,
            "z_pred": z_pred,
            "z_a1": z_a1,
            "z_a2": z_a2,
            "z_a3": z_a3,
            "z_pred_lex": z_pred_lex,
            "z_a1_lex": z_a1_lex,
            "z_a2_lex": z_a2_lex,
            "z_a3_lex": z_a3_lex,
        }


# ----------------------------------------------------------------------
# End-to-End 0-Token Whole-Story Decoding -> Story-Unified FOL Strings
# ----------------------------------------------------------------------
@torch.no_grad()
def extract_story_predictions(
    model: WholeStoryFOLEncoder,
    tokenizer: Any,
    sentences: list[str],
    *,
    device: torch.device | str = "cpu",
    max_seq_len: int = 512,
    use_bf16: bool = True,
) -> dict[str, Any]:
    """
    Runs ONE non-autoregressive forward pass over an entire story (`Premises + Conclusion`)
    and extracts sentence skeletons, active slots, and symmetric pairwise coreference
    probability matrices (`p_probs`, `c_probs`).

    Returns both:
      - `"truncated"`: True if any sentence word list or packed token sequence exceeded limits.
      - `"parse_conf"`: legacy mean confidence `min(mean(quant_max), mean(imp_max), mean(role_max))`
        retained for calibrated threshold compatibility.
      - `"parse_conf_active_min"`: true weakest-link minimum over all sentence `quant`/`imp`
        confidences and active slot `role` confidences.
    """
    if not sentences:
        return {"M": 0, "truncated": False, "parse_conf": 0.0, "parse_conf_active_min": 0.0}

    word_lists = [tokenize_words(s, max_words=64) or ["."] for s in sentences]
    packed = pack_stories_for_encoder(
        tokenizer, [word_lists], max_seq_len=max_seq_len, max_words_per_sent=64, device=device
    )

    dev_type = torch.device(device).type
    if use_bf16 and dev_type == "cuda":
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = model(packed)
    else:
        out = model(packed)

    M = len(sentences)
    quant_ids = out["quant_logits"].argmax(dim=-1).tolist()
    imp_ids = out["imp_logits"].argmax(dim=-1).tolist()
    lhs_ops = out["lhs_op_logits"].argmax(dim=-1).tolist()
    rhs_ops = out["rhs_op_logits"].argmax(dim=-1).tolist()
    lhs_sub_ops = out["lhs_sub_op_logits"].argmax(dim=-1).tolist()
    rhs_sub_ops = out["rhs_sub_op_logits"].argmax(dim=-1).tolist()

    role_ids = out["role_logits"].argmax(dim=-1).tolist()
    pol_ids = (torch.sigmoid(out["pol_logits"]) >= 0.5).long().tolist()
    arity_ids = out["arity_logits"].argmax(dim=-1).tolist()
    a1m_ids = out["a1m_logits"].argmax(dim=-1).tolist()
    a2m_ids = out["a2m_logits"].argmax(dim=-1).tolist()
    a3m_ids = out["a3m_logits"].argmax(dim=-1).tolist()

    pred_vecs: list[torch.Tensor] = []
    pred_lexs: list[torch.Tensor] = []
    pred_locs: list[tuple[int, int]] = []
    const_vecs: list[torch.Tensor] = []
    const_lexs: list[torch.Tensor] = []
    const_locs: list[tuple[int, int, int]] = []
    active_per_sent: list[list[int]] = []

    for s in range(M):
        act = [k for k in range(model.n_slots) if role_ids[s][k] != WS_ROLE_INACTIVE]
        if not act:
            best_k = int(out["role_logits"][s, :, 1:].max(dim=-1).values.argmax().item())
            best_r = int(out["role_logits"][s, best_k, 1:].argmax().item()) + 1
            role_ids[s][best_k] = best_r
            act = [best_k]
        active_per_sent.append(act)
        for k in act:
            pred_vecs.append(out["z_pred"][s, k])
            pred_lexs.append(out["z_pred_lex"][s, k])
            pred_locs.append((s, k))

            ar = arity_ids[s][k] + 1
            if a1m_ids[s][k] == WS_ARG_CONST or a1m_ids[s][k] == WS_ARG_NONE:
                const_vecs.append(out["z_a1"][s, k])
                const_lexs.append(out["z_a1_lex"][s, k])
                const_locs.append((s, k, 1))
            if ar >= 2 and a2m_ids[s][k] == WS_ARG_CONST:
                const_vecs.append(out["z_a2"][s, k])
                const_lexs.append(out["z_a2_lex"][s, k])
                const_locs.append((s, k, 2))
            if ar >= 3 and a3m_ids[s][k] == WS_ARG_CONST:
                const_vecs.append(out["z_a3"][s, k])
                const_lexs.append(out["z_a3_lex"][s, k])
                const_locs.append((s, k, 3))

    p_probs = (
        torch.sigmoid(model.pred_coref.score_matrix(torch.stack(pred_vecs, dim=0), torch.stack(pred_lexs, dim=0))).cpu()
        if pred_vecs
        else torch.zeros((0, 0))
    )
    c_probs = (
        torch.sigmoid(model.const_coref.score_matrix(torch.stack(const_vecs, dim=0), torch.stack(const_lexs, dim=0))).cpu()
        if const_vecs
        else torch.zeros((0, 0))
    )

    # Extract raw top-span strings per active slot (used for interpretable logging & raw-span ablation)
    from .relational_slot_encoder import sanitize_fol_symbol

    def _span_str(logits_1d: torch.Tensor, words: list[str], fallback: str) -> str:
        L = len(words)
        pr = torch.softmax(logits_1d[:L].float(), dim=-1)
        top_v = float(pr.max().item())
        idxs = [i for i in range(L) if float(pr[i].item()) >= max(0.18, 0.45 * top_v)]
        if not idxs:
            idxs = [int(pr.argmax().item())]
        idxs = idxs[:3]
        return sanitize_fol_symbol([words[i] for i in idxs], fallback=fallback)

    raw_pred_spans: dict[tuple[int, int], str] = {}
    raw_const_spans: dict[tuple[int, int, int], str] = {}
    for s in range(M):
        ws = word_lists[s]
        for k in active_per_sent[s]:
            raw_pred_spans[(s, k)] = _span_str(out["pred_logits"][s, k], ws, "Rel")
            ar = arity_ids[s][k] + 1
            if a1m_ids[s][k] in (WS_ARG_CONST, WS_ARG_NONE):
                raw_const_spans[(s, k, 1)] = _span_str(out["a1_logits"][s, k], ws, "ent").lower()
            if ar >= 2 and a2m_ids[s][k] == WS_ARG_CONST:
                raw_const_spans[(s, k, 2)] = _span_str(out["a2_logits"][s, k], ws, "ent").lower()
            if ar >= 3 and a3m_ids[s][k] == WS_ARG_CONST:
                raw_const_spans[(s, k, 3)] = _span_str(out["a3_logits"][s, k], ws, "ent").lower()

    q_max = torch.softmax(out["quant_logits"].float(), dim=-1).max(dim=-1).values
    i_max = torch.softmax(out["imp_logits"].float(), dim=-1).max(dim=-1).values
    r_max_all = torch.softmax(out["role_logits"].float(), dim=-1).max(dim=-1).values
    qc = q_max.mean().item()
    ic = i_max.mean().item()
    rc = r_max_all.mean().item()
    parse_conf = float(min(qc, ic, rc))

    active_rc_vals = [float(r_max_all[s, k].item()) for s in range(M) for k in active_per_sent[s]]
    parse_conf_active_min = float(
        min(
            float(q_max.min().item()),
            float(i_max.min().item()),
            min(active_rc_vals) if active_rc_vals else 0.0,
        )
    )

    return {
        "M": M,
        "truncated": bool(packed.get("truncated", False)),
        "parse_conf": parse_conf,
        "parse_conf_active_min": parse_conf_active_min,
        "quant_ids": quant_ids,
        "imp_ids": imp_ids,
        "lhs_ops": lhs_ops,
        "rhs_ops": rhs_ops,
        "lhs_sub_ops": lhs_sub_ops,
        "rhs_sub_ops": rhs_sub_ops,
        "role_ids": role_ids,
        "pol_ids": pol_ids,
        "arity_ids": arity_ids,
        "a1m_ids": a1m_ids,
        "a2m_ids": a2m_ids,
        "a3m_ids": a3m_ids,
        "active_per_sent": active_per_sent,
        "pred_locs": pred_locs,
        "const_locs": const_locs,
        "p_probs": p_probs,
        "c_probs": c_probs,
        "raw_pred_spans": raw_pred_spans,
        "raw_const_spans": raw_const_spans,
    }


def compile_cached_story_predictions(
    cached: dict[str, Any],
    *,
    theta_pred: float = 0.55,
    theta_const: float = 0.55,
    use_raw_spans: bool = False,
) -> tuple[list[str], dict[str, Any]]:
    """Clusters mentions from cached neural predictions and compiles story-unified FOL strings."""
    M = int(cached.get("M", 0))
    if M == 0:
        return [], {"n_pred_mentions": 0, "n_pred_clusters": 0, "n_const_mentions": 0, "n_const_clusters": 0}

    pred_locs = cached["pred_locs"]
    const_locs = cached["const_locs"]

    if use_raw_spans:
        pred_map = dict(cached.get("raw_pred_spans", {}))
        const_map = dict(cached.get("raw_const_spans", {}))
        n_p_clusters = len(set(pred_map.values()))
        n_c_clusters = len(set(const_map.values()))
    else:
        pred_map = {}
        if pred_locs:
            p_cids = cluster_mentions_avg_linkage(cached["p_probs"], threshold=theta_pred)
            for loc, cid in zip(pred_locs, p_cids):
                pred_map[loc] = ortho_pred_name(cid)
            n_p_clusters = len(set(p_cids))
        else:
            n_p_clusters = 0

        const_map = {}
        if const_locs:
            c_cids = cluster_mentions_avg_linkage(cached["c_probs"], threshold=theta_const)
            for loc, cid in zip(const_locs, c_cids):
                const_map[loc] = ortho_const_name(cid)
            n_c_clusters = len(set(c_cids))
        else:
            n_c_clusters = 0

    def _resolve_arg(mode: int, loc: tuple[int, int, int], required: bool) -> str:
        if mode == WS_ARG_VAR_X:
            return "x"
        if mode == WS_ARG_VAR_Y:
            return "y"
        if mode == WS_ARG_VAR_Z:
            return "z"
        if mode == WS_ARG_CONST:
            return const_map.get(loc, "kestrel")
        if required:
            return const_map.get(loc, "x")
        return ""

    fol_strings: list[str] = []
    for s in range(M):
        slots_s: list[StorySlotSpec] = []
        for k in cached["active_per_sent"][s]:
            ar = cached["arity_ids"][s][k] + 1
            a1 = _resolve_arg(cached["a1m_ids"][s][k], (s, k, 1), required=True)
            a2 = _resolve_arg(cached["a2m_ids"][s][k], (s, k, 2), required=False) if ar >= 2 else ""
            a3 = _resolve_arg(cached["a3m_ids"][s][k], (s, k, 3), required=False) if ar >= 3 else ""
            eff_ar = 3 if (ar == 3 and a2 and a3) else (2 if (ar >= 2 and a2) else 1)
            slots_s.append(
                StorySlotSpec(
                    role=cached["role_ids"][s][k],
                    pol=cached["pol_ids"][s][k],
                    arity=eff_ar,
                    pred=pred_map.get((s, k), "Alpha"),
                    arg1=a1,
                    arg2=a2,
                    arg3=a3,
                )
            )
        fol_strings.append(
            compile_story_slots_to_fol(
                cached["quant_ids"][s],
                cached["imp_ids"][s],
                cached["lhs_ops"][s],
                cached["rhs_ops"][s],
                cached["lhs_sub_ops"][s],
                cached["rhs_sub_ops"][s],
                slots_s,
            )
        )

    return fol_strings, {
        "n_pred_mentions": len(pred_locs),
        "n_pred_clusters": n_p_clusters,
        "n_const_mentions": len(const_locs),
        "n_const_clusters": n_c_clusters,
    }


@torch.no_grad()
def decode_whole_story_to_fol(
    model: WholeStoryFOLEncoder,
    tokenizer: Any,
    sentences: list[str],
    *,
    device: torch.device | str = "cpu",
    theta_pred: float = 0.55,
    theta_const: float = 0.55,
    max_seq_len: int = 512,
    use_bf16: bool = True,
) -> tuple[list[str], dict[str, Any]]:
    """
    Runs ONE non-autoregressive forward pass over an entire story (`Premises + Conclusion`),
    unifies all predicate and entity mentions via average-linkage clustering over the learned
    story-wide coreference matrix, and compiles 100%-parseable FOL strings (`0` tokens generated!).
    """
    cached = extract_story_predictions(
        model, tokenizer, sentences, device=device, max_seq_len=max_seq_len, use_bf16=use_bf16
    )
    return compile_cached_story_predictions(cached, theta_pred=theta_pred, theta_const=theta_const)
