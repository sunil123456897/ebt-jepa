"""
Brick 1: Non-Autoregressive `ByteSpanVSAEncoder` (`ebt_jepa/slot_encoder.py`):

A standalone ~13.5M-parameter, zero-LLM, zero-BPE, non-autoregressive neural encoder that
maps raw English sentences DIRECTLY into continuous Bochner/FHRR slot vectors on `S^{D-1}`
in a SINGLE parallel forward pass (~2 ms per theory, 0 token generation!).

Anti-memorization / OOD-by-construction inductive bias:
  1. **Intra-word Byte CNN** reads raw UTF-8 bytes (`0` fixed word vocabulary, `0` BPE).
  2. **6-layer Bidirectional Transformer + 2-layer Cross-Attention Slot Decoder** predicts
     `K = 4` parallel logic slots per sentence (`sent_is_rule`, `slot_active`, `subj_mode`
     in `{SPAN, VAR_X, PREV_ENT}`, `pol`, and token-level `subj_mask` / `pred_mask` pointers).
  3. **Hard-Thresholded Span Decoding into Frozen `IntraWordByteJL`:** predicted span
     pointers (`>= 0.45`, fallback argmax) select words that are normalized and encoded by
     frozen orthogonal byte-JL vectors — so unseen OOD entities (`Zorv-9X`, `Ксенон-77`) and
     unseen domains (`BirdsElec_OOD`) automatically retain `cos = 1.0` identity without ever
     appearing in train!
  4. **Pure Vector Grounding (`ground_and_solve_vector_episode`):** deduplicates entity vectors
     on `S^{d-1}`, instantiates `VAR_X` rules directly in vector space, binds `(e_subj, e_pred, pol)`
     via `FHRRAtomProjector`, and solves via `solve_single_goal_cosine_fc` (<2 ms).
"""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from .fhrr import FHRRAtomProjector, IntraWordByteJL
from .hopfield_dag import HornProblem, solve_single_goal_cosine_fc

_WORD_RE = re.compile(r"[A-Za-z0-9\u0400-\u04FF]+(?:['-][A-Za-z0-9\u0400-\u04FF]+)*|[.,;!?]")
SUBJ_SPAN = 0
SUBJ_VAR_X = 1
SUBJ_PREV_ENT = 2
N_SLOTS = 4


def tokenize_words(sentence: str, max_words: int = 64) -> list[str]:
    """Zero-BPE deterministic word+punctuation tokenizer supporting ASCII, Cyrillic, and hyphenated OOD IDs."""
    return _WORD_RE.findall(sentence.strip())[:max_words]


def encode_word_bytes_batch(
    word_lists: list[list[str]],
    *,
    max_word_bytes: int = 20,
    device: str | torch.device = "cpu",
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Returns:
      - `byte_ids`: `(B, L, max_word_bytes)` long in `[0..258]` (0 = PAD, 3..258 = UTF-8 bytes)
      - `word_mask`: `(B, L)` bool (True for real words, False for padding)
    """
    B = len(word_lists)
    L = max(1, max((len(ws) for ws in word_lists), default=1))
    byte_ids = torch.zeros((B, L, max_word_bytes), dtype=torch.long)
    word_mask = torch.zeros((B, L), dtype=torch.bool)
    for bi, ws in enumerate(word_lists):
        for wi, w in enumerate(ws):
            word_mask[bi, wi] = True
            bs = w.encode("utf-8")[:max_word_bytes]
            for ci, b in enumerate(bs):
                byte_ids[bi, wi, ci] = 3 + b
    return byte_ids.to(device), word_mask.to(device)


class ByteWordEncoder(nn.Module):
    """Encodes each word's raw UTF-8 byte sequence via multi-scale 1D convolutions (0 BPE)."""

    def __init__(self, d_model: int = 384, d_byte: int = 64):
        super().__init__()
        self.byte_emb = nn.Embedding(260, d_byte, padding_idx=0)
        self.conv2 = nn.Conv1d(d_byte, d_model // 2, kernel_size=2, padding=1)
        self.conv3 = nn.Conv1d(d_byte, d_model // 2, kernel_size=3, padding=1)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, byte_ids: torch.Tensor) -> torch.Tensor:
        # byte_ids: (B, L, C)
        B, L, C = byte_ids.shape
        x = self.byte_emb(byte_ids.view(B * L, C)).transpose(1, 2)  # (B*L, d_byte, C)
        mask = (byte_ids.view(B * L, C) != 0).unsqueeze(1)  # (B*L, 1, C)
        h2 = F.gelu(self.conv2(x)[:, :, :C]).masked_fill(~mask, -1e4).max(dim=-1).values
        h3 = F.gelu(self.conv3(x)[:, :, :C]).masked_fill(~mask, -1e4).max(dim=-1).values
        # Zero out padded words cleanly
        non_empty = mask.any(dim=-1).float()  # (B*L, 1)
        h = torch.cat([h2, h3], dim=-1) * non_empty
        return self.norm(h.view(B, L, -1))


class _SlotDecoderLayer(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.cross_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.n1 = nn.LayerNorm(d_model)
        self.n2 = nn.LayerNorm(d_model)
        self.n3 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, q: torch.Tensor, mem: torch.Tensor, key_padding_mask: torch.Tensor) -> torch.Tensor:
        q1 = self.n1(q)
        q = q + self.self_attn(q1, q1, q1, need_weights=False)[0]
        q2 = self.n2(q)
        q = q + self.cross_attn(q2, mem, mem, key_padding_mask=key_padding_mask, need_weights=False)[0]
        q = q + self.ff(self.n3(q))
        return q


class ByteSpanVSAEncoder(nn.Module):
    """
    ~13.5M-parameter non-autoregressive Text -> VSA Span-Pointer Encoder (`0` LLM, `0` BPE).

    Slot layout (`K = 4`):
      - If `sent_is_rule == 0` (`FACT`): active slots `0..3` are up to 4 facts in the sentence.
      - If `sent_is_rule == 1` (`RULE`): slot `3` is ALWAYS the conclusion `C`; active slots
        among `0, 1, 2` are `1..3` conjunctive premises `P1, P2, P3`.
    """

    def __init__(
        self,
        *,
        d_model: int = 384,
        n_heads: int = 6,
        n_enc_layers: int = 6,
        n_dec_layers: int = 2,
        d_ff: int = 1536,
        n_slots: int = N_SLOTS,
        max_words: int = 72,
        dropout: float = 0.1,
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

        self.slot_queries = nn.Parameter(torch.randn(1, n_slots, d_model) * 0.02)
        self.slot_dec = nn.ModuleList(
            [_SlotDecoderLayer(d_model, n_heads, d_ff, dropout=dropout) for _ in range(n_dec_layers)]
        )
        self.slot_norm = nn.LayerNorm(d_model)

        # Sentence-level head (FACT vs RULE)
        self.sent_rule_head = nn.Linear(d_model, 1)
        # Per-slot heads
        self.slot_active_head = nn.Linear(d_model, 1)
        self.slot_subj_mode_head = nn.Linear(d_model, 3)  # {SPAN, VAR_X, PREV_ENT}
        self.slot_pol_head = nn.Linear(d_model, 1)        # {0=AFF, 1=NEG}

        # Bilinear token-level span pointers (slot -> input words)
        self.q_subj = nn.Linear(d_model, d_model)
        self.k_subj = nn.Linear(d_model, d_model)
        self.q_pred = nn.Linear(d_model, d_model)
        self.k_pred = nn.Linear(d_model, d_model)

    def forward(self, byte_ids: torch.Tensor, word_mask: torch.Tensor) -> dict[str, torch.Tensor]:
        B, L, _ = byte_ids.shape
        pos = torch.arange(L, device=byte_ids.device).clamp_max(self.max_words - 1)
        x = self.word_enc(byte_ids) + self.pos_emb(pos).unsqueeze(0)
        pad_mask = ~word_mask  # True where padded
        H = self.enc_norm(self.encoder(x, src_key_padding_mask=pad_mask))

        # Mean-pool valid tokens for sentence type
        w_f = word_mask.float().unsqueeze(-1)
        h_pool = (H * w_f).sum(dim=1) / w_f.sum(dim=1).clamp_min(1.0)
        sent_rule_logits = self.sent_rule_head(h_pool).squeeze(-1)  # (B,)

        S = self.slot_queries.expand(B, -1, -1)
        for layer in self.slot_dec:
            S = layer(S, H, key_padding_mask=pad_mask)
        S = self.slot_norm(S)  # (B, K, D)

        scale = float(self.d_model) ** -0.5
        subj_logits = torch.matmul(self.q_subj(S), self.k_subj(H).transpose(1, 2)) * scale  # (B, K, L)
        pred_logits = torch.matmul(self.q_pred(S), self.k_pred(H).transpose(1, 2)) * scale  # (B, K, L)
        subj_logits = subj_logits.masked_fill(pad_mask.unsqueeze(1), -1e4)
        pred_logits = pred_logits.masked_fill(pad_mask.unsqueeze(1), -1e4)

        return {
            "sent_rule_logits": sent_rule_logits,               # (B,)
            "slot_active_logits": self.slot_active_head(S).squeeze(-1),  # (B, K)
            "slot_subj_mode_logits": self.slot_subj_mode_head(S),        # (B, K, 3)
            "slot_pol_logits": self.slot_pol_head(S).squeeze(-1),        # (B, K)
            "subj_logits": subj_logits,                         # (B, K, L)
            "pred_logits": pred_logits,                         # (B, K, L)
        }


@dataclass
class VectorSlotAtom:
    subj_mode: int              # SUBJ_SPAN, SUBJ_VAR_X, SUBJ_PREV_ENT
    subj_vec: torch.Tensor      # (d_jl,) unit vector (zero if VAR_X)
    pred_vec: torch.Tensor      # (d_jl,) unit vector
    pol: int                    # 0=AFF, 1=NEG
    label: str                  # human-readable trace built from pointed words (not used by VSA!)


_MORPH_EXCEPTIONS: frozenset[str] = frozenset({
    "james", "charles", "mars", "paris", "thomas", "lucas", "marcus",
    "status", "bus", "gas", "does", "goes", "was", "has", "is",
    "this", "its", "his", "as", "yes", "us", "plus", "thus",
})


def _norm_morph_word(w: str) -> str:
    """Lightweight morphological stem for 3rd-person singular verbs ('runs' -> 'run', 'visits' -> 'visit')."""
    wl = w.lower()
    if wl in _MORPH_EXCEPTIONS:
        return wl
    if len(wl) > 4 and wl.endswith("es") and wl[-3] in {"s", "x", "z", "h"}:
        return wl[:-2]
    if len(wl) > 3 and wl.endswith("s") and not wl.endswith("ss"):
        return wl[:-1]
    return wl


@torch.no_grad()
def decode_vector_slots_from_outputs(
    out: dict[str, torch.Tensor],
    word_lists: list[list[str]],
    byte_jl: IntraWordByteJL,
    *,
    span_threshold: float = 0.45,
) -> list[tuple[bool, list[VectorSlotAtom]]]:
    """
    Decode hard-thresholded pointer spans (`>= span_threshold`, fallback argmax) from a
    precomputed `ByteSpanVSAEncoder.forward` output dict into frozen `IntraWordByteJL` vectors.
    """
    if not word_lists:
        return []
    sent_is_rule = (torch.sigmoid(out["sent_rule_logits"]) >= 0.5).cpu().tolist()
    slot_active = (torch.sigmoid(out["slot_active_logits"]) >= 0.5).cpu().tolist()
    subj_modes = out["slot_subj_mode_logits"].argmax(dim=-1).cpu().tolist()
    slot_pols = (torch.sigmoid(out["slot_pol_logits"]) >= 0.5).long().cpu().tolist()
    subj_probs = torch.sigmoid(out["subj_logits"]).cpu()
    pred_probs = torch.sigmoid(out["pred_logits"]).cpu()

    jl_dev = next(byte_jl.buffers()).device
    d_jl = byte_jl.d_out

    results: list[tuple[bool, list[VectorSlotAtom]]] = []
    last_ent_vec: torch.Tensor | None = None
    last_ent_lbl: str = "prev"

    def _pool_span(ws: list[str], probs: torch.Tensor) -> tuple[torch.Tensor | None, str]:
        L_s = len(ws)
        if L_s == 0:
            return None, ""
        p_s = probs[:L_s]
        sel = [i for i in range(L_s) if float(p_s[i].item()) >= span_threshold]
        if not sel:
            sel = [int(torch.argmax(p_s).item())]
        toks = [ws[i] for i in sel]
        # Concatenate normalized span string and encode cleanly with IntraWordByteJL
        span_str = " ".join(_norm_morph_word(t) for t in toks)
        vec = byte_jl.encode_strings([span_str], device=jl_dev)[0].cpu()
        return vec, span_str

    for bi, ws in enumerate(word_lists):
        is_rule = bool(sent_is_rule[bi])
        atoms: list[VectorSlotAtom] = []
        if is_rule:
            # Premises in slots 0..2, conclusion in slot 3
            slot_order = [k for k in range(N_SLOTS - 1) if slot_active[bi][k]] + [N_SLOTS - 1]
        else:
            slot_order = [k for k in range(N_SLOTS) if slot_active[bi][k]]
            if not slot_order and len(ws) > 0:
                slot_order = [0]

        for k in slot_order:
            mode = int(subj_modes[bi][k])
            p_vec, p_lbl = _pool_span(ws, pred_probs[bi, k])
            if p_vec is None:
                continue
            pol = int(slot_pols[bi][k])
            if mode == SUBJ_VAR_X:
                s_vec = torch.zeros(d_jl)
                s_lbl = "X"
            elif mode == SUBJ_PREV_ENT and last_ent_vec is not None:
                s_vec = last_ent_vec
                s_lbl = last_ent_lbl
                mode = SUBJ_SPAN
            else:
                s_vec_opt, s_lbl = _pool_span(ws, subj_probs[bi, k])
                if s_vec_opt is None:
                    continue
                s_vec = s_vec_opt
                mode = SUBJ_SPAN
                if not is_rule:
                    last_ent_vec = s_vec
                    last_ent_lbl = s_lbl
            lbl = f"{'NOT(' if pol else ''}{s_lbl} {p_lbl}{')' if pol else ''}"
            atoms.append(VectorSlotAtom(subj_mode=mode, subj_vec=s_vec, pred_vec=p_vec, pol=pol, label=lbl))
        results.append((is_rule, atoms))
    return results


@torch.no_grad()
def extract_vector_slots_from_batch(
    encoder: ByteSpanVSAEncoder,
    byte_jl: IntraWordByteJL,
    sentences: list[str],
    *,
    device: str | torch.device = "cpu",
    span_threshold: float = 0.45,
) -> list[tuple[bool, list[VectorSlotAtom]]]:
    """
    Single parallel non-autoregressive pass converting raw sentences -> `VectorSlotAtom`s
    by decoding hard-thresholded spans (`>= span_threshold`, default `0.45`) into
    `IntraWordByteJL` vectors.
    Returns list of `(is_rule, atoms)` where for `is_rule=True`, the LAST atom is the conclusion
    and all preceding atoms are conjunctive premises.
    """
    if not sentences:
        return []
    word_lists = [tokenize_words(s, max_words=encoder.max_words) for s in sentences]
    byte_ids, word_mask = encode_word_bytes_batch(
        word_lists, max_word_bytes=getattr(encoder, "max_word_bytes", 20), device=device
    )
    out = encoder(byte_ids, word_mask)
    return decode_vector_slots_from_outputs(out, word_lists, byte_jl, span_threshold=span_threshold)


@torch.no_grad()
def solve_vector_episode_zero_llm(
    theory_slots: list[tuple[bool, list[VectorSlotAtom]]],
    query_slots: tuple[bool, list[VectorSlotAtom]],
    byte_jl: IntraWordByteJL,
    fhrr: FHRRAtomProjector,
    *,
    tau: float = -9.00,
    cos_threshold: float = 0.88,
    cleanup_beta: float = 24.0,
) -> dict[str, Any]:
    """
    100% Vector-Space Grounding & Soft VSA Cosine-FC Reasoning (`0` LLM, `0` string matching!):
      1. Collects unique entity vectors `E_ents` on `S^{d-1}` (cosine dedup `< 0.96`).
      2. Instantiates `VAR_X` rules directly across `E_ents` in vector space.
      3. Binds `(e_subj, e_pred, pol)` via `FHRRAtomProjector` + 1-step Episodic Hopfield Cleanup.
      4. Evaluates `Q` and `NOT Q` via `solve_single_goal_cosine_fc` (<2 ms).
    """
    dev = next(fhrr.buffers()).device
    d_jl = byte_jl.d_out

    true_s = byte_jl.encode_strings(["__true__"], device="cpu")[0]
    true_p = byte_jl.encode_strings(["__always__"], device="cpu")[0]

    # 1. Discover unique concrete entity vectors in pure vector space (cos dedup < 0.96)
    ent_vecs: list[torch.Tensor] = []
    ent_lbls: list[str] = []

    def _reg_ent(v: torch.Tensor, lbl: str) -> None:
        vn = F.normalize(v, dim=-1)
        for ev in ent_vecs:
            if float((vn * ev).sum().item()) >= 0.96:
                return
        ent_vecs.append(vn)
        ent_lbls.append(lbl)

    _, q_atoms = query_slots
    if not q_atoms:
        return {"answer": "Unknown", "energy_q": 0.0, "energy_not_q": 0.0, "depth": 0, "proof": []}
    q_atom = q_atoms[0]
    if q_atom.subj_mode == SUBJ_SPAN:
        _reg_ent(q_atom.subj_vec, q_atom.label.split()[0])

    for is_rule, atoms in theory_slots:
        for a in atoms:
            if a.subj_mode == SUBJ_SPAN:
                _reg_ent(a.subj_vec, a.label.split()[0])
    if not ent_vecs:
        ent_vecs.append(F.normalize(torch.ones(d_jl), dim=-1))
        ent_lbls.append("__e0__")
    ent_vecs = ent_vecs[:12]

    # 2. Build vector atom pool + grounded Horn triples `(p_id, q_id, c_id)`
    s_pool: list[torch.Tensor] = [true_s]
    p_pool: list[torch.Tensor] = [true_p]
    pol_pool: list[int] = [0]
    lbl_pool: list[str] = ["TRUE"]

    def _add_atom(sv: torch.Tensor, pv: torch.Tensor, pol: int, lbl: str) -> int:
        idx = len(s_pool)
        s_pool.append(sv)
        p_pool.append(pv)
        pol_pool.append(int(pol))
        lbl_pool.append(lbl)
        return idx

    ax_ids: list[int] = [0]  # TRUE atom
    rule_ids: list[tuple[int, int, int]] = []
    tmp_cnt = 0

    for is_rule, atoms in theory_slots:
        if not is_rule:
            for a in atoms:
                if a.subj_mode == SUBJ_SPAN:
                    ax_ids.append(_add_atom(a.subj_vec, a.pred_vec, a.pol, a.label))
        else:
            if len(atoms) < 2:
                continue
            prems, concl = atoms[:-1], atoms[-1]
            has_var = any(a.subj_mode == SUBJ_VAR_X for a in atoms)
            inst_list = list(range(len(ent_vecs))) if has_var else [0]
            for ei in inst_list:
                ev = ent_vecs[ei]
                p_ids = [
                    _add_atom(ev if a.subj_mode == SUBJ_VAR_X else a.subj_vec, a.pred_vec, a.pol, a.label)
                    for a in prems
                ]
                c_id = _add_atom(
                    ev if concl.subj_mode == SUBJ_VAR_X else concl.subj_vec,
                    concl.pred_vec,
                    concl.pol,
                    concl.label,
                )
                if len(p_ids) == 1:
                    rule_ids.append((p_ids[0], 0, c_id))
                elif len(p_ids) == 2:
                    rule_ids.append((p_ids[0], p_ids[1], c_id))
                else:
                    cur = p_ids[0]
                    for p_mid in p_ids[1:-1]:
                        tmp_cnt += 1
                        tv = byte_jl.encode_strings([f"__conj_{tmp_cnt}__"], device="cpu")[0]
                        nxt = _add_atom(ev, tv, 0, f"conj_{tmp_cnt}")
                        rule_ids.append((cur, p_mid, nxt))
                        cur = nxt
                    rule_ids.append((cur, p_ids[-1], c_id))

    q_sv = ent_vecs[0] if q_atom.subj_mode == SUBJ_VAR_X else q_atom.subj_vec
    q_id = _add_atom(q_sv, q_atom.pred_vec, q_atom.pol, q_atom.label)
    nq_id = _add_atom(q_sv, q_atom.pred_vec, 1 - q_atom.pol, f"NOT({q_atom.label})")

    e_sub = torch.stack(s_pool, dim=0).to(dev)
    e_prd = torch.stack(p_pool, dim=0).to(dev)
    pol_t = torch.tensor(pol_pool, device=dev, dtype=torch.long)

    # Deduplicated episodic cleanup memories (only unique vectors by cos < 0.995)
    u_sub = torch.stack(ent_vecs + [true_s], dim=0).to(dev)
    Z = fhrr.bind(e_sub, e_prd, pol_t, mem_subj=u_sub, cleanup_beta=cleanup_beta)

    rq = solve_single_goal_cosine_fc(
        HornProblem(axioms=ax_ids, rules=rule_ids, goal=q_id),
        Z,
        max_waves=8,
        cos_threshold=cos_threshold,
    )
    rnq = solve_single_goal_cosine_fc(
        HornProblem(axioms=ax_ids, rules=rule_ids, goal=nq_id),
        Z,
        max_waves=8,
        cos_threshold=cos_threshold,
    )
    eq, enq = float(rq["energy_per_step"]), float(rnq["energy_per_step"])
    if eq <= tau and eq <= enq:
        verdict, win = "True", rq
    elif enq <= tau and enq < eq:
        verdict, win = "False", rnq
    else:
        verdict, win = "Unknown", (rq if eq <= enq else rnq)

    proof = (
        []
        if verdict == "Unknown"
        else [f"[{lbl_pool[x]}] ^ [{lbl_pool[y]}] -> [{lbl_pool[w]}]" for x, y, w in win["steps"]]
    )
    return {
        "answer": verdict,
        "energy_q": round(eq, 3),
        "energy_not_q": round(enq, 3),
        "depth": int(win["depth"]),
        "proof": proof,
    }
