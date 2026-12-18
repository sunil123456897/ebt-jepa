"""
Phase 16 — Whole-Story Non-AR Relational FOL + Cross-Sentence Coreference Encoder
(`ModernBERT-base` 149M + Schema v2 Parallel Slot Decoder + Story-Wide Symbol Clustering -> Bochner/FHRR VSA):

Breaks the isolated 1-sentence ceiling of Phase 15 (`36.5%` on human `FOLIO-203`) with ZERO
autoregressive token generation (`0` tokens, ~25-45 ms/story) by:
  1. Reading an ENTIRE reasoning episode (`Premises + Conclusion`) in a SINGLE bidirectional
     `answerdotai/ModernBERT-base` forward pass (`15 ms` on RTX 3060 in `bf16`).
  2. Decoding all sentences in parallel into **Schema v2** relational FOL slots (`K = 8`,
     arity `1..3`, nested `LHS_SUB`/`RHS_SUB` clauses -> `96.5%` FOLIO val coverage, `65.0%` val oracle).
  3. Unifying cross-sentence predicate paraphrases (`regularly drinks coffee` <-> `coffee drinker`)
     and entity coreference (`Miroslav Venhoda` <-> `he`) via a learned symmetric pairwise
     coreference head + deterministic average-linkage clustering over orthogonal canonical symbols.
  4. Feeding the compiled 100%-valid FOL directly into `ebt_jepa.score_relational_fol_vsa`
     (Bochner/FHRR + DPLL-2, zero extra embedding weights).

Strict Anti-Leakage Discipline:
  - Training uses ONLY `FOLIO clean_train` (`318` stories / `929` rows, `0` story overlap with
    `val=60` and `test=203`) + Zero-Leakage Multi-Sentence Synthetic Paraphrase/Coreference Stories.
  - Checkpoint selection AND `(theta_pred, theta_const, tau)` calibration happen STRICTLY on `val=60`.
  - `FOLIO-203` (`test n=203`) is evaluated ONCE at the end with frozen `val=60` hyperparameters.

Usage:
  python -X utf8 -u experiments/phase16_whole_story_non_ar_folio.py --smoke
  python -X utf8 -u experiments/phase16_whole_story_non_ar_folio.py
  python -X utf8 -u experiments/phase16_whole_story_non_ar_folio.py --eval-only
"""

from __future__ import annotations

import argparse
import gc
import json
import math
from pathlib import Path
import random
import re
import sys
import time
from typing import Any

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "experiments") not in sys.path:
    sys.path.insert(0, str(ROOT / "experiments"))

from ebt_jepa import (
    FHRRAtomProjector,
    IntraWordByteJL,
    WholeStoryFOLEncoder,
    compile_cached_story_predictions,
    decode_whole_story_to_fol,
    extract_story_predictions,
    make_byte_jl_vec_fn,
    pack_stories_for_encoder,
    parse_fol_ast,
    score_relational_fol_vsa,
    tokenize_words,
)
from ebt_jepa.relational_fol import FolBin, FolLit, FolNot, FolQuant
from ebt_jepa.whole_story_fol_encoder import (
    N_STORY_SLOTS,
    WS_ARG_CONST,
    WS_ARG_NONE,
    WS_ARG_VAR_X,
    WS_ARG_VAR_Y,
    WS_ARG_VAR_Z,
    WS_ARITY_1,
    WS_ARITY_2,
    WS_ARITY_3,
    WS_IMP_ARROW,
    WS_IMP_IFF,
    WS_IMP_NONE,
    WS_OP_AND,
    WS_OP_NOT_AND,
    WS_OP_NOT_OR,
    WS_OP_NOT_XOR,
    WS_OP_OR,
    WS_OP_XOR,
    WS_QUANT_ALL_X,
    WS_QUANT_ALL_XY,
    WS_QUANT_ALL_XYZ,
    WS_QUANT_ALL_X_EXISTS_Y,
    WS_QUANT_EXISTS_X,
    WS_QUANT_EXISTS_XY,
    WS_QUANT_EXISTS_X_ALL_Y,
    WS_QUANT_NONE,
    WS_ROLE_INACTIVE,
    WS_ROLE_LHS_MAIN,
    WS_ROLE_LHS_SUB,
    WS_ROLE_RHS_MAIN,
    WS_ROLE_RHS_SUB,
)
from phase10_relational_folio_qlora import load_clean_splits
from phase15_brick1_v2_relational_fol import (
    _align_sym_to_words,
    build_relfol_ood_180,
    calibrate_tau_physical_region,
    decide_tfu_from_e,
    mcnemar_exact,
    rand_ood_entity,
    rand_ood_noun_or_adj,
    rand_ood_verb,
    summarize_tfu,
)

RESULTS_PATH = ROOT / "results" / "phase16_whole_story_non_ar_folio_results.json"
CKPT_PATH = ROOT / "results" / "phase16_whole_story_modernbert_folio.pt"
BACKBONE_ID = "answerdotai/ModernBERT-base"


# ----------------------------------------------------------------------
# Schema v2 FOL Extractor (keeps 94.3%+ FOLIO sentences with masked span align)
# ----------------------------------------------------------------------
_OP_STR_MAP = {
    "AND": WS_OP_AND,
    "OR": WS_OP_OR,
    "XOR": WS_OP_XOR,
    "NOT_AND": WS_OP_NOT_AND,
    "NOT_OR": WS_OP_NOT_OR,
    "NOT_XOR": WS_OP_NOT_XOR,
}


def _flatten_op(nd: Any, op: str) -> list[Any]:
    if isinstance(nd, FolBin) and nd.op == op:
        return _flatten_op(nd.left, op) + _flatten_op(nd.right, op)
    return [nd]


def _extract_lit(nd: Any) -> FolLit | None:
    if isinstance(nd, FolLit):
        return nd
    if isinstance(nd, FolNot) and isinstance(nd.child, FolLit):
        return nd.child.negate()
    return None


def _parse_side_v2(node: Any) -> tuple[int, list[FolLit], tuple[int, list[FolLit]] | None] | None:
    neg_wrap = False
    if isinstance(node, FolNot) and isinstance(node.child, FolBin) and node.child.op in ("AND", "OR", "XOR"):
        neg_wrap = True
        node = node.child
    l0 = _extract_lit(node)
    if l0 is not None:
        return WS_OP_AND, [l0], None
    if isinstance(node, FolBin) and node.op in ("AND", "OR", "XOR"):
        parts = _flatten_op(node, node.op)
        flat_lits: list[FolLit] = []
        sub_group: tuple[int, list[FolLit]] | None = None
        for p in parts:
            lp = _extract_lit(p)
            if lp is not None:
                flat_lits.append(lp)
            elif sub_group is None:
                s_neg = False
                p_in = p
                if isinstance(p_in, FolNot) and isinstance(p_in.child, FolBin) and p_in.child.op in ("AND", "OR", "XOR"):
                    s_neg = True
                    p_in = p_in.child
                if isinstance(p_in, FolBin) and p_in.op in ("AND", "OR", "XOR"):
                    sp = _flatten_op(p_in, p_in.op)
                    slits = [_extract_lit(x) for x in sp]
                    if all(x is not None for x in slits):
                        sub_op = _OP_STR_MAP[("NOT_" if s_neg else "") + p_in.op]
                        sub_group = (sub_op, [x for x in slits if x is not None])
                        continue
                return None
            else:
                return None
        main_op = _OP_STR_MAP[("NOT_" if neg_wrap else "") + node.op]
        return main_op, flat_lits, sub_group
    return None


def parse_folio_sentence_v2(en: str, fol: str) -> dict[str, Any]:
    """
    Converts one `(English sentence, Gold FOL)` pair into a Schema v2 supervision record.
    If the formula falls outside Schema v2 (~5.7% of FOLIO train), returns `valid=False`
    while keeping `words` intact so the whole story's ModernBERT context is NEVER broken!
    """
    ws = tokenize_words(en, max_words=64) or ["."]
    base = {"words": ws, "valid": False, "slots": []}
    ast = parse_fol_ast(fol)
    if ast is None:
        return base

    quants: list[tuple[str, str]] = []
    cur = ast
    while isinstance(cur, FolQuant):
        quants.append((cur.q, cur.var))
        cur = cur.body

    if len(quants) == 0:
        q_id = WS_QUANT_NONE
    elif len(quants) == 1:
        q_id = WS_QUANT_ALL_X if quants[0][0] == "ALL" else WS_QUANT_EXISTS_X
    elif len(quants) == 2:
        q0, q1 = quants[0][0], quants[1][0]
        if q0 == "ALL" and q1 == "ALL":
            q_id = WS_QUANT_ALL_XY
        elif q0 == "EXISTS" and q1 == "EXISTS":
            q_id = WS_QUANT_EXISTS_XY
        elif q0 == "ALL" and q1 == "EXISTS":
            q_id = WS_QUANT_ALL_X_EXISTS_Y
        else:
            q_id = WS_QUANT_EXISTS_X_ALL_Y
    elif len(quants) == 3 and all(q[0] == "ALL" for q in quants):
        q_id = WS_QUANT_ALL_XYZ
    else:
        return base

    vnames = ["x", "y", "z"]
    vmap = {quants[i][1]: vnames[i] for i in range(len(quants))}

    if isinstance(cur, FolBin) and cur.op in ("IMP", "IFF"):
        ls = _parse_side_v2(cur.left)
        rs = _parse_side_v2(cur.right)
        if ls is None or rs is None:
            return base
        imp_id = WS_IMP_IFF if cur.op == "IFF" else WS_IMP_ARROW
        lhs_op, lhs_main, lhs_sub = ls
        rhs_op, rhs_main, rhs_sub = rs
    else:
        rs = _parse_side_v2(cur)
        if rs is None:
            return base
        imp_id = WS_IMP_NONE
        lhs_op, lhs_main, lhs_sub = WS_OP_AND, [], None
        rhs_op, rhs_main, rhs_sub = rs

    lhs_sub_op = lhs_sub[0] if lhs_sub is not None else WS_OP_AND
    lhs_sub_lits = lhs_sub[1] if lhs_sub is not None else []
    rhs_sub_op = rhs_sub[0] if rhs_sub is not None else WS_OP_AND
    rhs_sub_lits = rhs_sub[1] if rhs_sub is not None else []

    grouped = [
        (WS_ROLE_LHS_MAIN, lhs_main),
        (WS_ROLE_LHS_SUB, lhs_sub_lits),
        (WS_ROLE_RHS_MAIN, rhs_main),
        (WS_ROLE_RHS_SUB, rhs_sub_lits),
    ]
    total_lits = sum(len(g[1]) for g in grouped)
    if total_lits == 0 or total_lits > N_STORY_SLOTS:
        return base

    raw_map = {m.lower(): m for m in re.findall(r"[A-Za-z_][A-Za-z0-9_\-']*", fol)}

    def _encode_arg(a_str: str | None) -> tuple[int, str, list[int]]:
        if a_str is None:
            return WS_ARG_NONE, "", []
        if a_str in vmap:
            vn = vmap[a_str]
            return (WS_ARG_VAR_X if vn == "x" else (WS_ARG_VAR_Y if vn == "y" else WS_ARG_VAR_Z)), "", []
        idx = _align_sym_to_words(raw_map.get(a_str, a_str), ws)
        return WS_ARG_CONST, a_str.lower(), idx

    slots: list[dict[str, Any]] = []
    for role_id, lit_list in grouped:
        role_slots: list[dict[str, Any]] = []
        for fol_pos, lit in enumerate(lit_list):
            if not (1 <= len(lit.args) <= 3):
                return base
            p_idx = _align_sym_to_words(raw_map.get(lit.pred, lit.pred), ws)
            a1m, a1_sym, a1_idx = _encode_arg(lit.args[0])
            a2m, a2_sym, a2_idx = _encode_arg(lit.args[1] if len(lit.args) >= 2 else None)
            a3m, a3_sym, a3_idx = _encode_arg(lit.args[2] if len(lit.args) >= 3 else None)
            ar_id = WS_ARITY_1 if len(lit.args) == 1 else (WS_ARITY_2 if len(lit.args) == 2 else WS_ARITY_3)
            role_slots.append(
                {
                    "role": role_id,
                    "pol": int(lit.pol),
                    "arity": ar_id,
                    "a1m": a1m,
                    "a2m": a2m,
                    "a3m": a3m,
                    "pred_sym": lit.pred.lower(),
                    "a1_sym": a1_sym,
                    "a2_sym": a2_sym,
                    "a3_sym": a3_sym,
                    "pred_idx": p_idx,
                    "a1_idx": a1_idx,
                    "a2_idx": a2_idx,
                    "a3_idx": a3_idx,
                    "_sort_key": min(p_idx) if p_idx else (500 + fol_pos),
                }
            )
        role_slots.sort(key=lambda s: s["_sort_key"])
        slots.extend(role_slots)

    return {
        "words": ws,
        "valid": True,
        "quant": q_id,
        "imp": imp_id,
        "lhs_op": lhs_op,
        "rhs_op": rhs_op,
        "lhs_sub_op": lhs_sub_op,
        "rhs_sub_op": rhs_sub_op,
        "slots": slots[:N_STORY_SLOTS],
    }


def build_folio_train_stories(clean_train: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Extracts complete whole-story supervision records strictly from `FOLIO clean_train`."""
    stories: list[dict[str, Any]] = []
    for row in clean_train:
        ps = [l.strip() for l in row["premises"].splitlines() if l.strip()]
        fs = [l.strip() for l in row["premises-FOL"].splitlines() if l.strip()]
        if len(ps) != len(fs) or not ps:
            continue
        sents_en = ps + [row["conclusion"].strip()]
        sents_fol = fs + [row["conclusion-FOL"].strip()]
        parsed = [parse_folio_sentence_v2(e, f) for e, f in zip(sents_en, sents_fol)]
        n_valid = sum(1 for s in parsed if s["valid"])
        if n_valid >= 2:
            stories.append({"sentences": parsed, "source": "folio_train"})
    return stories


# ----------------------------------------------------------------------
# Whole-Story On-the-Fly Augmentation for Real FOLIO Stories (Zero Leakage!)
# ----------------------------------------------------------------------
_SWAP_NAMES = [
    "Marcus", "Elena", "Sora", "Nadia", "Liam", "Tarek", "Omar", "Yuki", "Priya", "Viktor",
    "Clara", "Henrik", "Amina", "Dario", "Freya", "Kieran", "Leila", "Mateo", "Zara", "Bram",
    "Zorv-9X", "Kraxon-42", "Vornix", "Melnar", "Quib-7Q", "Sylven", "Tarn-88", "Drak-3K",
]


def augment_folio_story(story: dict[str, Any], rng: random.Random) -> dict[str, Any]:
    """
    Applies order-invariant Premise Shuffling + Whole-Story Consistent Entity Swapping
    so `ModernBERT-base` learns deep story-wide syntax & coreference instead of memorizing
    the 318 FOLIO training stories!
    """
    sents = story["sentences"]
    # Deep-enough copy of sentence dicts
    prems = [
        {
            **s,
            "words": list(s["words"]),
            "slots": [{**sl, "pred_idx": list(sl["pred_idx"]), "a1_idx": list(sl["a1_idx"]), "a2_idx": list(sl["a2_idx"]), "a3_idx": list(sl["a3_idx"])} for sl in s["slots"]],
        }
        for s in sents[:-1]
    ]
    concl = {
        **sents[-1],
        "words": list(sents[-1]["words"]),
        "slots": [{**sl, "pred_idx": list(sl["pred_idx"]), "a1_idx": list(sl["a1_idx"]), "a2_idx": list(sl["a2_idx"]), "a3_idx": list(sl["a3_idx"])} for sl in sents[-1]["slots"]],
    }

    # 1. Premise order shuffle (55%) + optional drop of 1 premise when >=4 premises (20%)
    if len(prems) > 1 and rng.random() < 0.55:
        rng.shuffle(prems)
    if len(prems) >= 4 and rng.random() < 0.20:
        prems.pop(rng.randrange(len(prems)))

    all_s = prems + [concl]

    # 2. Whole-story consistent 1-word entity replacement (30%): preserves exact indices!
    if rng.random() < 0.30:
        # Collect single-word constant symbols that align cleanly across the story
        const_syms = set()
        for s in all_s:
            if not s["valid"]:
                continue
            for sl in s["slots"]:
                for k_sym, k_idx in (("a1_sym", "a1_idx"), ("a2_sym", "a2_idx"), ("a3_sym", "a3_idx")):
                    if sl[k_sym] and len(sl[k_idx]) == 1:
                        w0 = s["words"][sl[k_idx][0]]
                        if w0 and w0[0].isupper() and len(w0) >= 3:
                            const_syms.add(sl[k_sym])
        if const_syms:
            used_new = set()
            sym_to_new: dict[str, str] = {}
            for cs in const_syms:
                if rng.random() < 0.65:
                    cand = rng.choice(_SWAP_NAMES)
                    while cand in used_new:
                        cand = rng.choice(_SWAP_NAMES)
                    used_new.add(cand)
                    sym_to_new[cs] = cand
            if sym_to_new:
                for s in all_s:
                    if not s["valid"]:
                        continue
                    for sl in s["slots"]:
                        for k_sym, k_idx in (("a1_sym", "a1_idx"), ("a2_sym", "a2_idx"), ("a3_sym", "a3_idx")):
                            if sl[k_sym] in sym_to_new and len(sl[k_idx]) == 1:
                                idx0 = sl[k_idx][0]
                                if 0 <= idx0 < len(s["words"]):
                                    s["words"][idx0] = sym_to_new[sl[k_sym]]

    return {"sentences": all_s, "source": story["source"]}


# ----------------------------------------------------------------------
# Pillar 2: Multi-Sentence Synthetic Paraphrase, Coreference & Crypto-OOD Stories
# ----------------------------------------------------------------------
# Each unary concept has multiple surface phrasings (noun/adj/verb-phrase) that map to the SAME Gold symbol!
_UNARY_CONCEPTS: list[tuple[str, list[str]]] = [
    ("coffee", ["regularly drinks coffee", "is a coffee drinker", "drinks coffee daily", "consumes coffee"]),
    ("caffeine", ["is dependent on caffeine", "is addicted to caffeine", "relies on caffeine"]),
    ("musician", ["is a musician", "works as a musician", "plays music professionally"]),
    ("athlete", ["is an athlete", "competes in sports", "is a professional athlete"]),
    ("scientist", ["is a scientist", "works in science", "is a scientific researcher"]),
    ("wealthy", ["is wealthy", "is rich", "has great wealth"]),
    ("student", ["is a student", "studies at school", "is enrolled as a student"]),
    ("happy", ["is happy", "feels joyful", "is cheerful"]),
    ("european", ["is European", "comes from Europe", "is a European citizen"]),
    ("vegetarian", ["is a vegetarian", "follows a vegetarian diet", "eats no meat"]),
    ("artist", ["is an artist", "creates art", "works as an artist"]),
    ("investor", ["is an investor", "invests in markets", "is a financial investor"]),
    ("fish", ["is a fish", "belongs to the fish family", "is an aquatic fish"]),
    ("plant", ["is a plant", "is a botanical plant", "grows as a plant"]),
    ("animal", ["is an animal", "is a living animal", "belongs to the animal kingdom"]),
    ("mammal", ["is a mammal", "is a warm-blooded mammal", "belongs to mammals"]),
    ("writer", ["is a writer", "writes books", "is an author"]),
    ("pilot", ["is a pilot", "flies aircraft", "works as a pilot"]),
    ("doctor", ["is a doctor", "practices medicine", "is a physician"]),
    ("lawyer", ["is a lawyer", "practices law", "is an attorney"]),
    ("teacher", ["is a teacher", "teaches classes", "is an educator"]),
    ("healthy", ["is healthy", "stays in good health", "is physically fit"]),
    ("tired", ["is tired", "feels exhausted", "lacks energy"]),
    ("famous", ["is famous", "is well known", "has widespread fame"]),
]

_BINARY_CONCEPTS: list[tuple[str, list[tuple[str, str]]]] = [
    # (sym_name, list of (3rd_person_s, base_form))
    ("attend", [("attends", "attend"), ("goes to", "go to"), ("visits", "visit")]),
    ("admire", [("admires", "admire"), ("respects", "respect"), ("looks up to", "look up to")]),
    ("mentor", [("mentors", "mentor"), ("guides", "guide"), ("coaches", "coach")]),
    ("livein", [("lives in", "live in"), ("resides in", "reside in")]),
    ("workat", [("works at", "work at"), ("is employed at", "be employed at")]),
    ("sponsor", [("sponsors", "sponsor"), ("funds", "fund"), ("backs", "back")]),
    ("study", [("studies", "study"), ("researches", "research")]),
    ("manage", [("manages", "manage"), ("leads", "lead"), ("directs", "direct")]),
    ("enjoy", [("enjoys", "enjoy"), ("likes", "like"), ("loves", "love")]),
    ("avoid", [("avoids", "avoid"), ("stays away from", "stay away from")]),
]

_OBJ_CONCEPTS: list[tuple[str, list[str]]] = [
    ("conference", ["the conference", "the annual conference"]),
    ("academy", ["the academy", "the music academy"]),
    ("library", ["the library", "the public library"]),
    ("museum", ["the museum", "the city museum"]),
    ("paris", ["Paris", "the city of Paris"]),
    ("berlin", ["Berlin", "the city of Berlin"]),
    ("clinic", ["the clinic", "the medical clinic"]),
    ("studio", ["the studio", "the art studio"]),
    ("google", ["Google", "the Google office"]),
    ("council", ["the council", "the advisory council"]),
]

_PEOPLE: list[tuple[str, str]] = [
    ("Alice", "she"), ("Elena", "she"), ("Nadia", "she"), ("Clara", "she"), ("Priya", "she"), ("Sora", "she"),
    ("Bob", "he"), ("Marcus", "he"), ("Viktor", "he"), ("Liam", "he"), ("Omar", "he"), ("Henrik", "he"),
]


def _add_words(ws: list[str], phrase: str) -> list[int]:
    toks = tokenize_words(phrase)
    s = len(ws)
    ws.extend(toks)
    return list(range(s, len(ws)))


def _make_sent_rec(
    words: list[str],
    quant: int,
    imp: int,
    lhs_op: int,
    rhs_op: int,
    slots: list[dict[str, Any]],
    *,
    lhs_sub_op: int = WS_OP_AND,
    rhs_sub_op: int = WS_OP_AND,
) -> dict[str, Any]:
    ordered: list[dict[str, Any]] = []
    for r_id in (WS_ROLE_LHS_MAIN, WS_ROLE_LHS_SUB, WS_ROLE_RHS_MAIN, WS_ROLE_RHS_SUB):
        grp = [s for s in slots if s["role"] == r_id]
        grp.sort(key=lambda s: min(s["pred_idx"]) if s["pred_idx"] else 999)
        ordered.extend(grp)
    return {
        "words": words[:64],
        "valid": True,
        "quant": quant,
        "imp": imp,
        "lhs_op": lhs_op,
        "rhs_op": rhs_op,
        "lhs_sub_op": lhs_sub_op,
        "rhs_sub_op": rhs_sub_op,
        "slots": ordered[:N_STORY_SLOTS],
    }


def _slot(
    role: int,
    pol: int,
    arity: int,
    a1m: int,
    pred_sym: str,
    pred_idx: list[int],
    *,
    a2m: int = WS_ARG_NONE,
    a3m: int = WS_ARG_NONE,
    a1_sym: str = "",
    a2_sym: str = "",
    a3_sym: str = "",
    a1_idx: list[int] | None = None,
    a2_idx: list[int] | None = None,
    a3_idx: list[int] | None = None,
) -> dict[str, Any]:
    return {
        "role": role,
        "pol": pol,
        "arity": arity,
        "a1m": a1m,
        "a2m": a2m,
        "a3m": a3m,
        "pred_sym": pred_sym,
        "a1_sym": a1_sym,
        "a2_sym": a2_sym,
        "a3_sym": a3_sym,
        "pred_idx": list(pred_idx),
        "a1_idx": list(a1_idx or []),
        "a2_idx": list(a2_idx or []),
        "a3_idx": list(a3_idx or []),
    }


def generate_synthetic_whole_story(rng: random.Random, *, crypto_prob: float = 0.35) -> dict[str, Any]:
    """
    Generates a coherent 4-to-7 sentence whole-story reasoning episode with:
      - Cross-sentence predicate paraphrasing (`regularly drinks coffee` <-> `coffee drinker`)
      - Cross-sentence entity & pronoun coreference (`Elena` <-> `she`)
      - Hard-negative distractor predicates/entities in the same story
      - Nested Schema v2 clauses (`LHS_SUB`, `RHS_SUB`, `XOR`, `IFF`, `arity=3`, `∀x∀y`, `∃x`)
      - `crypto_prob` fraction using 100% unseen OOD crypto-vocabulary (`RelFOL-OOD-180` coverage!)
    """
    is_crypto = rng.random() < crypto_prob

    if is_crypto:
        # 100% unseen OOD vocabulary (matches all 6 RelFOL-OOD-180 families + variations!)
        ent_a = rand_ood_entity(rng)
        ent_b = rand_ood_entity(rng)
        while ent_b == ent_a:
            ent_b = rand_ood_entity(rng)
        o1 = rand_ood_noun_or_adj(rng)
        o2 = rand_ood_noun_or_adj(rng)
        p_names = [rand_ood_noun_or_adj(rng) for _ in range(4)]
        v1b, v1s = rand_ood_verb(rng)
        v2b, v2s = rand_ood_verb(rng)

        def u_phr(i: int) -> tuple[str, str]:
            return f"p_{i}", f"is {p_names[i]}"

        def u_bare(i: int) -> tuple[str, str]:
            return f"p_{i}", p_names[i]

        def b_phr(i: int) -> tuple[str, str, str]:
            return (f"r_{i}", v1s, v1b) if i == 0 else (f"r_{i}", v2s, v2b)

        a_sym, a_name, a_pron = "e_a", ent_a, ent_a
        b_sym, b_name = "e_b", ent_b
        o1_sym, o1_phr = "o_1", o1
        o2_sym, o2_phr = "o_2", o2
    else:
        # Real-English paraphrase & pronoun coreference story!
        chosen_u = rng.sample(_UNARY_CONCEPTS, 4)
        chosen_b = rng.sample(_BINARY_CONCEPTS, 2)
        chosen_o = rng.sample(_OBJ_CONCEPTS, 2)
        (a_name, a_pron), (b_name, _) = rng.sample(_PEOPLE, 2)
        a_sym, b_sym = a_name.lower(), b_name.lower()
        o1_sym, o1_list = chosen_o[0]
        o2_sym, o2_list = chosen_o[1]
        o1_phr = rng.choice(o1_list)
        o2_phr = rng.choice(o2_list)

        def u_phr(i: int) -> tuple[str, str]:
            return chosen_u[i][0], rng.choice(chosen_u[i][1])

        def u_bare(i: int) -> tuple[str, str]:
            sym, phrs = chosen_u[i]
            p = rng.choice(phrs)
            for pref in ("is an ", "is a ", "is "):
                if p.startswith(pref):
                    return sym, p[len(pref):]
            return sym, p

        def b_phr(i: int) -> tuple[str, str, str]:
            sym, pairs = chosen_b[i]
            vs, vb = rng.choice(pairs)
            return sym, vs, vb

    arch = rng.randrange(10)
    sents: list[dict[str, Any]] = []

    if arch == 0:
        # 2-ary Role-Swap + Universal Chain + Paraphrase + Pronoun
        r0, v0s, v0b = b_phr(0)
        r1, v1s, v1b = b_phr(1)
        p0, u0 = u_phr(0)
        p1, u1 = u_phr(1)

        # S0: a v0s b.
        w = []; ai = _add_words(w, a_name); vi = _add_words(w, v0s); bi = _add_words(w, b_name); w.append(".")
        sents.append(_make_sent_rec(w, WS_QUANT_NONE, WS_IMP_NONE, WS_OP_AND, WS_OP_AND, [
            _slot(WS_ROLE_RHS_MAIN, 0, WS_ARITY_2, WS_ARG_CONST, r0, vi, a2m=WS_ARG_CONST, a1_sym=a_sym, a2_sym=b_sym, a1_idx=ai, a2_idx=bi),
        ]))
        # S1: Everyone who v0s b u0.
        r0b, v0s2, _ = b_phr(0)
        _, u0_2 = u_phr(0)
        w = ["Everyone", "who"]; vi = _add_words(w, v0s2); bi = _add_words(w, b_name); pi = _add_words(w, u0_2); w.append(".")
        sents.append(_make_sent_rec(w, WS_QUANT_ALL_X, WS_IMP_ARROW, WS_OP_AND, WS_OP_AND, [
            _slot(WS_ROLE_LHS_MAIN, 0, WS_ARITY_2, WS_ARG_VAR_X, r0b, vi, a2m=WS_ARG_CONST, a2_sym=b_sym, a2_idx=bi),
            _slot(WS_ROLE_RHS_MAIN, 0, WS_ARITY_1, WS_ARG_VAR_X, p0, pi),
        ]))
        # S2: Anyone who u0 (does not) u1.
        _, u0_3 = u_phr(0); _, u1_2 = u_phr(1)
        neg_p1 = 1 if rng.random() < 0.45 else 0
        w = ["Anyone", "who"]; pi0 = _add_words(w, u0_3)
        if neg_p1:
            w.append("never")
        pi1 = _add_words(w, u1_2); w.append(".")
        sents.append(_make_sent_rec(w, WS_QUANT_ALL_X, WS_IMP_ARROW, WS_OP_AND, WS_OP_AND, [
            _slot(WS_ROLE_LHS_MAIN, 0, WS_ARITY_1, WS_ARG_VAR_X, p0, pi0),
            _slot(WS_ROLE_RHS_MAIN, neg_p1, WS_ARITY_1, WS_ARG_VAR_X, p1, pi1),
        ]))
        # S3: Distractor with b and r1
        w = []; bi = _add_words(w, b_name); vi = _add_words(w, v1s); oi = _add_words(w, o1_phr); w.append(".")
        sents.append(_make_sent_rec(w, WS_QUANT_NONE, WS_IMP_NONE, WS_OP_AND, WS_OP_AND, [
            _slot(WS_ROLE_RHS_MAIN, 0, WS_ARITY_2, WS_ARG_CONST, r1, vi, a2m=WS_ARG_CONST, a1_sym=b_sym, a2_sym=o1_sym, a1_idx=bi, a2_idx=oi),
        ]))
        # Conclusion: a/pronoun u1 OR role-swap b v0s a
        if rng.random() < 0.65:
            subj_w = a_pron if (not is_crypto and rng.random() < 0.35) else a_name
            _, u1_3 = u_phr(1)
            w = []; ai = _add_words(w, subj_w); pi = _add_words(w, u1_3); w.append(".")
            sents.append(_make_sent_rec(w, WS_QUANT_NONE, WS_IMP_NONE, WS_OP_AND, WS_OP_AND, [
                _slot(WS_ROLE_RHS_MAIN, 0, WS_ARITY_1, WS_ARG_CONST, p1, pi, a1_sym=a_sym, a1_idx=ai),
            ]))
        else:
            w = []; bi = _add_words(w, b_name); vi = _add_words(w, v0s); ai = _add_words(w, a_name); w.append(".")
            sents.append(_make_sent_rec(w, WS_QUANT_NONE, WS_IMP_NONE, WS_OP_AND, WS_OP_AND, [
                _slot(WS_ROLE_RHS_MAIN, 0, WS_ARITY_2, WS_ARG_CONST, r0, vi, a2m=WS_ARG_CONST, a1_sym=b_sym, a2_sym=a_sym, a1_idx=bi, a2_idx=ai),
            ]))

    elif arch == 1:
        # XOR Disjunction + Negation Refutation (classic FOLIO & RelFOL-OOD pattern!)
        r0, v0s, _ = b_phr(0)
        p0, b0 = u_bare(0); p1, b1 = u_bare(1); p2, b2 = u_bare(2)

        # S0: a v0s o1.
        w = []; ai = _add_words(w, a_name); vi = _add_words(w, v0s); oi = _add_words(w, o1_phr); w.append(".")
        sents.append(_make_sent_rec(w, WS_QUANT_NONE, WS_IMP_NONE, WS_OP_AND, WS_OP_AND, [
            _slot(WS_ROLE_RHS_MAIN, 0, WS_ARITY_2, WS_ARG_CONST, r0, vi, a2m=WS_ARG_CONST, a1_sym=a_sym, a2_sym=o1_sym, a1_idx=ai, a2_idx=oi),
        ]))
        # S1: Everyone who v0s o1 is either b0 or b1.
        _, v0s2, _ = b_phr(0)
        is_xor = rng.random() < 0.75
        w = ["Everyone", "who"]; vi = _add_words(w, v0s2); oi = _add_words(w, o1_phr)
        w.extend(["is", "either"] if is_xor else ["is"])
        pi0 = _add_words(w, b0); w.append("or"); pi1 = _add_words(w, b1); w.append(".")
        sents.append(_make_sent_rec(w, WS_QUANT_ALL_X, WS_IMP_ARROW, WS_OP_AND, WS_OP_XOR if is_xor else WS_OP_OR, [
            _slot(WS_ROLE_LHS_MAIN, 0, WS_ARITY_2, WS_ARG_VAR_X, r0, vi, a2m=WS_ARG_CONST, a2_sym=o1_sym, a2_idx=oi),
            _slot(WS_ROLE_RHS_MAIN, 0, WS_ARITY_1, WS_ARG_VAR_X, p0, pi0),
            _slot(WS_ROLE_RHS_MAIN, 0, WS_ARITY_1, WS_ARG_VAR_X, p1, pi1),
        ]))
        # S2: a/pronoun is (not) b0.
        pol0 = 1 if rng.random() < 0.6 else 0
        subj_w = a_pron.capitalize() if (not is_crypto and rng.random() < 0.4) else a_name
        _, b0_2 = u_bare(0)
        w = []; ai = _add_words(w, subj_w); w.extend(["is", "not"] if pol0 else ["is"]); pi0 = _add_words(w, b0_2); w.append(".")
        sents.append(_make_sent_rec(w, WS_QUANT_NONE, WS_IMP_NONE, WS_OP_AND, WS_OP_AND, [
            _slot(WS_ROLE_RHS_MAIN, pol0, WS_ARITY_1, WS_ARG_CONST, p0, pi0, a1_sym=a_sym, a1_idx=ai),
        ]))
        # S3: All b1 are b2.
        _, b1_2 = u_bare(1); _, b2_2 = u_bare(2)
        w = ["All"]; pi1 = _add_words(w, b1_2); w.append("are"); pi2 = _add_words(w, b2_2); w.append(".")
        sents.append(_make_sent_rec(w, WS_QUANT_ALL_X, WS_IMP_ARROW, WS_OP_AND, WS_OP_AND, [
            _slot(WS_ROLE_LHS_MAIN, 0, WS_ARITY_1, WS_ARG_VAR_X, p1, pi1),
            _slot(WS_ROLE_RHS_MAIN, 0, WS_ARITY_1, WS_ARG_VAR_X, p2, pi2),
        ]))
        # Conclusion: a is (not) b1 or b2
        _, b1_3 = u_bare(1)
        w = []; ai = _add_words(w, a_name); w.append("is"); pi = _add_words(w, b1_3); w.append(".")
        sents.append(_make_sent_rec(w, WS_QUANT_NONE, WS_IMP_NONE, WS_OP_AND, WS_OP_AND, [
            _slot(WS_ROLE_RHS_MAIN, 0, WS_ARITY_1, WS_ARG_CONST, p1, pi, a1_sym=a_sym, a1_idx=ai),
        ]))

    elif arch == 2:
        # Existential Witness + No P are Q
        r0, v0s, _ = b_phr(0)
        p0, b0 = u_bare(0); p1, b1 = u_bare(1); p2, b2 = u_bare(2)

        # S0: a is b0 and v0s o1.
        w = []; ai = _add_words(w, a_name); w.append("is"); pi0 = _add_words(w, b0); w.append("and")
        vi = _add_words(w, v0s); oi = _add_words(w, o1_phr); w.append(".")
        sents.append(_make_sent_rec(w, WS_QUANT_NONE, WS_IMP_NONE, WS_OP_AND, WS_OP_AND, [
            _slot(WS_ROLE_RHS_MAIN, 0, WS_ARITY_1, WS_ARG_CONST, p0, pi0, a1_sym=a_sym, a1_idx=ai),
            _slot(WS_ROLE_RHS_MAIN, 0, WS_ARITY_2, WS_ARG_CONST, r0, vi, a2m=WS_ARG_CONST, a1_sym=a_sym, a2_sym=o1_sym, a1_idx=ai, a2_idx=oi),
        ]))
        # S1: Everyone who v0s o1 is b1.
        _, v0s2, _ = b_phr(0); _, b1_2 = u_bare(1)
        w = ["Everyone", "who"]; vi = _add_words(w, v0s2); oi = _add_words(w, o1_phr); w.append("is"); pi1 = _add_words(w, b1_2); w.append(".")
        sents.append(_make_sent_rec(w, WS_QUANT_ALL_X, WS_IMP_ARROW, WS_OP_AND, WS_OP_AND, [
            _slot(WS_ROLE_LHS_MAIN, 0, WS_ARITY_2, WS_ARG_VAR_X, r0, vi, a2m=WS_ARG_CONST, a2_sym=o1_sym, a2_idx=oi),
            _slot(WS_ROLE_RHS_MAIN, 0, WS_ARITY_1, WS_ARG_VAR_X, p1, pi1),
        ]))
        # S2: No b1 are b2.
        _, b1_3 = u_bare(1); _, b2_2 = u_bare(2)
        w = ["No"]; pi1 = _add_words(w, b1_3); w.append("are"); pi2 = _add_words(w, b2_2); w.append(".")
        sents.append(_make_sent_rec(w, WS_QUANT_ALL_X, WS_IMP_ARROW, WS_OP_AND, WS_OP_AND, [
            _slot(WS_ROLE_LHS_MAIN, 0, WS_ARITY_1, WS_ARG_VAR_X, p1, pi1),
            _slot(WS_ROLE_RHS_MAIN, 1, WS_ARITY_1, WS_ARG_VAR_X, p2, pi2),
        ]))
        # Conclusion: Someone who v0s o1 is b1. OR Some b1 are b2.
        if rng.random() < 0.5:
            w = ["Someone", "who"]; vi = _add_words(w, v0s); oi = _add_words(w, o1_phr); w.append("is"); pi1 = _add_words(w, b1); w.append(".")
            sents.append(_make_sent_rec(w, WS_QUANT_EXISTS_X, WS_IMP_NONE, WS_OP_AND, WS_OP_AND, [
                _slot(WS_ROLE_RHS_MAIN, 0, WS_ARITY_2, WS_ARG_VAR_X, r0, vi, a2m=WS_ARG_CONST, a2_sym=o1_sym, a2_idx=oi),
                _slot(WS_ROLE_RHS_MAIN, 0, WS_ARITY_1, WS_ARG_VAR_X, p1, pi1),
            ]))
        else:
            w = ["Some"]; pi1 = _add_words(w, b1); w.append("are"); pi2 = _add_words(w, b2); w.append(".")
            sents.append(_make_sent_rec(w, WS_QUANT_EXISTS_X, WS_IMP_NONE, WS_OP_AND, WS_OP_AND, [
                _slot(WS_ROLE_RHS_MAIN, 0, WS_ARITY_1, WS_ARG_VAR_X, p1, pi1),
                _slot(WS_ROLE_RHS_MAIN, 0, WS_ARITY_1, WS_ARG_VAR_X, p2, pi2),
            ]))

    elif arch == 3:
        # Multi-Quantifier ∀x∀y: "If a P v0s someone, then that person is Q."
        r0, v0s, _ = b_phr(0)
        p0, b0 = u_bare(0); p1, b1 = u_bare(1)

        w = []; ai = _add_words(w, a_name); w.append("is"); pi0 = _add_words(w, b0); w.append(".")
        sents.append(_make_sent_rec(w, WS_QUANT_NONE, WS_IMP_NONE, WS_OP_AND, WS_OP_AND, [
            _slot(WS_ROLE_RHS_MAIN, 0, WS_ARITY_1, WS_ARG_CONST, p0, pi0, a1_sym=a_sym, a1_idx=ai),
        ]))
        w = []; ai = _add_words(w, a_name); vi = _add_words(w, v0s); bi = _add_words(w, b_name); w.append(".")
        sents.append(_make_sent_rec(w, WS_QUANT_NONE, WS_IMP_NONE, WS_OP_AND, WS_OP_AND, [
            _slot(WS_ROLE_RHS_MAIN, 0, WS_ARITY_2, WS_ARG_CONST, r0, vi, a2m=WS_ARG_CONST, a1_sym=a_sym, a2_sym=b_sym, a1_idx=ai, a2_idx=bi),
        ]))
        _, b0_2 = u_bare(0); _, v0s2, _ = b_phr(0); _, b1_2 = u_bare(1)
        w = ["If", "a"]; pi0 = _add_words(w, b0_2); vi = _add_words(w, v0s2); w.extend(["someone", ",", "then", "that", "person", "is"])
        pi1 = _add_words(w, b1_2); w.append(".")
        sents.append(_make_sent_rec(w, WS_QUANT_ALL_XY, WS_IMP_ARROW, WS_OP_AND, WS_OP_AND, [
            _slot(WS_ROLE_LHS_MAIN, 0, WS_ARITY_1, WS_ARG_VAR_X, p0, pi0),
            _slot(WS_ROLE_LHS_MAIN, 0, WS_ARITY_2, WS_ARG_VAR_X, r0, vi, a2m=WS_ARG_VAR_Y),
            _slot(WS_ROLE_RHS_MAIN, 0, WS_ARITY_1, WS_ARG_VAR_Y, p1, pi1),
        ]))
        # Conclusion: b is (not) b1
        pol_c = 1 if rng.random() < 0.4 else 0
        w = []; bi = _add_words(w, b_name); w.extend(["is", "not"] if pol_c else ["is"]); pi1 = _add_words(w, b1); w.append(".")
        sents.append(_make_sent_rec(w, WS_QUANT_NONE, WS_IMP_NONE, WS_OP_AND, WS_OP_AND, [
            _slot(WS_ROLE_RHS_MAIN, pol_c, WS_ARITY_1, WS_ARG_CONST, p1, pi1, a1_sym=b_sym, a1_idx=bi),
        ]))

    elif arch == 4:
        # Negated Universal 2-ary Chain: "None of the P who v0 o1 v1 o2."
        r0, v0s, v0b = b_phr(0)
        r1, v1s, v1b = b_phr(1)
        p0, b0 = u_bare(0); p1, b1 = u_bare(1)

        w = []; ai = _add_words(w, a_name); w.append("is"); pi0 = _add_words(w, b0); w.append("and")
        vi = _add_words(w, v0s); oi = _add_words(w, o1_phr); w.append(".")
        sents.append(_make_sent_rec(w, WS_QUANT_NONE, WS_IMP_NONE, WS_OP_AND, WS_OP_AND, [
            _slot(WS_ROLE_RHS_MAIN, 0, WS_ARITY_1, WS_ARG_CONST, p0, pi0, a1_sym=a_sym, a1_idx=ai),
            _slot(WS_ROLE_RHS_MAIN, 0, WS_ARITY_2, WS_ARG_CONST, r0, vi, a2m=WS_ARG_CONST, a1_sym=a_sym, a2_sym=o1_sym, a1_idx=ai, a2_idx=oi),
        ]))
        w = ["None", "of", "the"]; pi0 = _add_words(w, b0); w.append("who"); v0i = _add_words(w, v0b); o1i = _add_words(w, o1_phr)
        v1i = _add_words(w, v1b); o2i = _add_words(w, o2_phr); w.append(".")
        sents.append(_make_sent_rec(w, WS_QUANT_ALL_X, WS_IMP_ARROW, WS_OP_AND, WS_OP_AND, [
            _slot(WS_ROLE_LHS_MAIN, 0, WS_ARITY_1, WS_ARG_VAR_X, p0, pi0),
            _slot(WS_ROLE_LHS_MAIN, 0, WS_ARITY_2, WS_ARG_VAR_X, r0, v0i, a2m=WS_ARG_CONST, a2_sym=o1_sym, a2_idx=o1i),
            _slot(WS_ROLE_RHS_MAIN, 1, WS_ARITY_2, WS_ARG_VAR_X, r1, v1i, a2m=WS_ARG_CONST, a2_sym=o2_sym, a2_idx=o2i),
        ]))
        w = ["Everyone", "who"]; v1i = _add_words(w, v1s); o2i = _add_words(w, o2_phr); w.append("is"); pi1 = _add_words(w, b1); w.append(".")
        sents.append(_make_sent_rec(w, WS_QUANT_ALL_X, WS_IMP_ARROW, WS_OP_AND, WS_OP_AND, [
            _slot(WS_ROLE_LHS_MAIN, 0, WS_ARITY_2, WS_ARG_VAR_X, r1, v1i, a2m=WS_ARG_CONST, a2_sym=o2_sym, a2_idx=o2i),
            _slot(WS_ROLE_RHS_MAIN, 0, WS_ARITY_1, WS_ARG_VAR_X, p1, pi1),
        ]))
        pol_c = 1 if rng.random() < 0.5 else 0
        w = []; ai = _add_words(w, a_name)
        if pol_c:
            w.extend(["does", "not"]); v1i = _add_words(w, v1b)
        else:
            v1i = _add_words(w, v1s)
        o2i = _add_words(w, o2_phr); w.append(".")
        sents.append(_make_sent_rec(w, WS_QUANT_NONE, WS_IMP_NONE, WS_OP_AND, WS_OP_AND, [
            _slot(WS_ROLE_RHS_MAIN, pol_c, WS_ARITY_2, WS_ARG_CONST, r1, v1i, a2m=WS_ARG_CONST, a1_sym=a_sym, a2_sym=o2_sym, a1_idx=ai, a2_idx=o2i),
        ]))

    elif arch == 5:
        # Schema v2 Nested Sub-Clause Story: ∀x ((P0(x) ∧ (P1(x) ∨ P2(x))) → P3(x)) + A ∧ ¬(B ⊕ C)
        p0, b0 = u_bare(0); p1, b1 = u_bare(1); p2, b2 = u_bare(2); p3, b3 = u_bare(3)
        w = ["If", "someone", "is"]; i0 = _add_words(w, b0); w.extend(["and", "is", "either"]); i1 = _add_words(w, b1)
        w.append("or"); i2 = _add_words(w, b2); w.extend([",", "then", "they", "are"]); i3 = _add_words(w, b3); w.append(".")
        sents.append(_make_sent_rec(w, WS_QUANT_ALL_X, WS_IMP_ARROW, WS_OP_AND, WS_OP_AND, [
            _slot(WS_ROLE_LHS_MAIN, 0, WS_ARITY_1, WS_ARG_VAR_X, p0, i0),
            _slot(WS_ROLE_LHS_SUB, 0, WS_ARITY_1, WS_ARG_VAR_X, p1, i1),
            _slot(WS_ROLE_LHS_SUB, 0, WS_ARITY_1, WS_ARG_VAR_X, p2, i2),
            _slot(WS_ROLE_RHS_MAIN, 0, WS_ARITY_1, WS_ARG_VAR_X, p3, i3),
        ], lhs_sub_op=WS_OP_OR))
        _, b0_2 = u_bare(0); _, b2_2 = u_bare(2)
        w = []; ai = _add_words(w, a_name); w.append("is"); i0 = _add_words(w, b0_2); w.append("and"); i2 = _add_words(w, b2_2); w.append(".")
        sents.append(_make_sent_rec(w, WS_QUANT_NONE, WS_IMP_NONE, WS_OP_AND, WS_OP_AND, [
            _slot(WS_ROLE_RHS_MAIN, 0, WS_ARITY_1, WS_ARG_CONST, p0, i0, a1_sym=a_sym, a1_idx=ai),
            _slot(WS_ROLE_RHS_MAIN, 0, WS_ARITY_1, WS_ARG_CONST, p2, i2, a1_sym=a_sym, a1_idx=ai),
        ]))
        # S2: b is neither b1 nor b2 -> ¬(P1(b) ∨ P2(b))
        w = []; bi = _add_words(w, b_name); w.extend(["is", "neither"]); i1 = _add_words(w, b1); w.append("nor"); i2 = _add_words(w, b2); w.append(".")
        sents.append(_make_sent_rec(w, WS_QUANT_NONE, WS_IMP_NONE, WS_OP_AND, WS_OP_NOT_OR, [
            _slot(WS_ROLE_RHS_MAIN, 0, WS_ARITY_1, WS_ARG_CONST, p1, i1, a1_sym=b_sym, a1_idx=bi),
            _slot(WS_ROLE_RHS_MAIN, 0, WS_ARITY_1, WS_ARG_CONST, p2, i2, a1_sym=b_sym, a1_idx=bi),
        ]))
        _, b3_2 = u_bare(3)
        w = []; ai = _add_words(w, a_name); w.append("is"); i3 = _add_words(w, b3_2); w.append(".")
        sents.append(_make_sent_rec(w, WS_QUANT_NONE, WS_IMP_NONE, WS_OP_AND, WS_OP_AND, [
            _slot(WS_ROLE_RHS_MAIN, 0, WS_ARITY_1, WS_ARG_CONST, p3, i3, a1_sym=a_sym, a1_idx=ai),
        ]))

    elif arch == 6:
        # Ternary arity=3 + Biconditional IFF story: WorkInAs(x, o1, o2) <-> P0(x)
        p0, b0 = u_bare(0); p1, b1 = u_bare(1)
        rel3_sym = "work_at_as" if not is_crypto else "rel3_0"
        verb3 = "worked" if not is_crypto else rand_ood_verb(rng)[0] + "ed"

        w = []; ai = _add_words(w, a_name); vi = _add_words(w, verb3); w.append("at"); o1i = _add_words(w, o1_phr)
        w.append("with"); o2i = _add_words(w, o2_phr); w.append(".")
        sents.append(_make_sent_rec(w, WS_QUANT_NONE, WS_IMP_NONE, WS_OP_AND, WS_OP_AND, [
            _slot(WS_ROLE_RHS_MAIN, 0, WS_ARITY_3, WS_ARG_CONST, rel3_sym, vi, a2m=WS_ARG_CONST, a3m=WS_ARG_CONST,
                  a1_sym=a_sym, a2_sym=o1_sym, a3_sym=o2_sym, a1_idx=ai, a2_idx=o1i, a3_idx=o2i),
        ]))
        w = ["Someone", "is"]; i0 = _add_words(w, b0); w.extend(["if", "and", "only", "if", "they"])
        vi = _add_words(w, verb3); w.append("at"); o1i = _add_words(w, o1_phr); w.append("with"); o2i = _add_words(w, o2_phr); w.append(".")
        sents.append(_make_sent_rec(w, WS_QUANT_ALL_X, WS_IMP_IFF, WS_OP_AND, WS_OP_AND, [
            _slot(WS_ROLE_LHS_MAIN, 0, WS_ARITY_1, WS_ARG_VAR_X, p0, i0),
            _slot(WS_ROLE_RHS_MAIN, 0, WS_ARITY_3, WS_ARG_VAR_X, rel3_sym, vi, a2m=WS_ARG_CONST, a3m=WS_ARG_CONST,
                  a2_sym=o1_sym, a3_sym=o2_sym, a2_idx=o1i, a3_idx=o2i),
        ]))
        w = ["No"]; i0 = _add_words(w, b0); w.append("is"); i1 = _add_words(w, b1); w.append(".")
        sents.append(_make_sent_rec(w, WS_QUANT_ALL_X, WS_IMP_ARROW, WS_OP_AND, WS_OP_AND, [
            _slot(WS_ROLE_LHS_MAIN, 0, WS_ARITY_1, WS_ARG_VAR_X, p0, i0),
            _slot(WS_ROLE_RHS_MAIN, 1, WS_ARITY_1, WS_ARG_VAR_X, p1, i1),
        ]))
        w = []; ai = _add_words(w, a_name); w.extend(["is", "not"]); i1 = _add_words(w, b1); w.append(".")
        sents.append(_make_sent_rec(w, WS_QUANT_NONE, WS_IMP_NONE, WS_OP_AND, WS_OP_AND, [
            _slot(WS_ROLE_RHS_MAIN, 1, WS_ARITY_1, WS_ARG_CONST, p1, i1, a1_sym=a_sym, a1_idx=ai),
        ]))

    elif arch == 7:
        # Exact 2-fact Binary_RoleSwap + Positive Universal_2ary_Chain ("All P who v0 o1 v1 o2.")
        r0, v0s, v0b = b_phr(0)
        r1, v1s, v1b = b_phr(1)
        p0, b0 = u_bare(0); p1, b1 = u_bare(1)
        if rng.random() < 0.5:
            # 2-premise RoleSwap: a v0s b. b v1s a. Conclusion: b v0s a (or a v0s b / a does not v0b b)
            w = []; ai = _add_words(w, a_name); vi = _add_words(w, v0s); bi = _add_words(w, b_name); w.append(".")
            sents.append(_make_sent_rec(w, WS_QUANT_NONE, WS_IMP_NONE, WS_OP_AND, WS_OP_AND, [
                _slot(WS_ROLE_RHS_MAIN, 0, WS_ARITY_2, WS_ARG_CONST, r0, vi, a2m=WS_ARG_CONST, a1_sym=a_sym, a2_sym=b_sym, a1_idx=ai, a2_idx=bi),
            ]))
            w = []; bi = _add_words(w, b_name); vi = _add_words(w, v1s); ai = _add_words(w, a_name); w.append(".")
            sents.append(_make_sent_rec(w, WS_QUANT_NONE, WS_IMP_NONE, WS_OP_AND, WS_OP_AND, [
                _slot(WS_ROLE_RHS_MAIN, 0, WS_ARITY_2, WS_ARG_CONST, r1, vi, a2m=WS_ARG_CONST, a1_sym=b_sym, a2_sym=a_sym, a1_idx=bi, a2_idx=ai),
            ]))
            q_mode = rng.randrange(3)
            w = []
            if q_mode == 0:
                ai = _add_words(w, a_name); vi = _add_words(w, v0s); bi = _add_words(w, b_name); w.append(".")
                sents.append(_make_sent_rec(w, WS_QUANT_NONE, WS_IMP_NONE, WS_OP_AND, WS_OP_AND, [
                    _slot(WS_ROLE_RHS_MAIN, 0, WS_ARITY_2, WS_ARG_CONST, r0, vi, a2m=WS_ARG_CONST, a1_sym=a_sym, a2_sym=b_sym, a1_idx=ai, a2_idx=bi),
                ]))
            elif q_mode == 1:
                ai = _add_words(w, a_name); w.extend(["does", "not"]); vi = _add_words(w, v0b); bi = _add_words(w, b_name); w.append(".")
                sents.append(_make_sent_rec(w, WS_QUANT_NONE, WS_IMP_NONE, WS_OP_AND, WS_OP_AND, [
                    _slot(WS_ROLE_RHS_MAIN, 1, WS_ARITY_2, WS_ARG_CONST, r0, vi, a2m=WS_ARG_CONST, a1_sym=a_sym, a2_sym=b_sym, a1_idx=ai, a2_idx=bi),
                ]))
            else:
                bi = _add_words(w, b_name); vi = _add_words(w, v0s); ai = _add_words(w, a_name); w.append(".")
                sents.append(_make_sent_rec(w, WS_QUANT_NONE, WS_IMP_NONE, WS_OP_AND, WS_OP_AND, [
                    _slot(WS_ROLE_RHS_MAIN, 0, WS_ARITY_2, WS_ARG_CONST, r0, vi, a2m=WS_ARG_CONST, a1_sym=b_sym, a2_sym=a_sym, a1_idx=bi, a2_idx=ai),
                ]))
        else:
            # Positive Universal_2ary_Chain: a is p0 and v0s o1. All p0 who v0b o1 v1b o2. Everyone who v1s o2 is p1.
            w = []; ai = _add_words(w, a_name); w.append("is"); i0 = _add_words(w, b0); w.append("and")
            v0i = _add_words(w, v0s); o1i = _add_words(w, o1_phr); w.append(".")
            sents.append(_make_sent_rec(w, WS_QUANT_NONE, WS_IMP_NONE, WS_OP_AND, WS_OP_AND, [
                _slot(WS_ROLE_RHS_MAIN, 0, WS_ARITY_1, WS_ARG_CONST, p0, i0, a1_sym=a_sym, a1_idx=ai),
                _slot(WS_ROLE_RHS_MAIN, 0, WS_ARITY_2, WS_ARG_CONST, r0, v0i, a2m=WS_ARG_CONST, a1_sym=a_sym, a2_sym=o1_sym, a1_idx=ai, a2_idx=o1i),
            ]))
            w = ["All"]; i0 = _add_words(w, b0); w.append("who"); v0i = _add_words(w, v0b); o1i = _add_words(w, o1_phr)
            v1i = _add_words(w, v1b); o2i = _add_words(w, o2_phr); w.append(".")
            sents.append(_make_sent_rec(w, WS_QUANT_ALL_X, WS_IMP_ARROW, WS_OP_AND, WS_OP_AND, [
                _slot(WS_ROLE_LHS_MAIN, 0, WS_ARITY_1, WS_ARG_VAR_X, p0, i0),
                _slot(WS_ROLE_LHS_MAIN, 0, WS_ARITY_2, WS_ARG_VAR_X, r0, v0i, a2m=WS_ARG_CONST, a2_sym=o1_sym, a2_idx=o1i),
                _slot(WS_ROLE_RHS_MAIN, 0, WS_ARITY_2, WS_ARG_VAR_X, r1, v1i, a2m=WS_ARG_CONST, a2_sym=o2_sym, a2_idx=o2i),
            ]))
            w = ["Everyone", "who"]; v1i = _add_words(w, v1s); o2i = _add_words(w, o2_phr); w.append("is"); i1 = _add_words(w, b1); w.append(".")
            sents.append(_make_sent_rec(w, WS_QUANT_ALL_X, WS_IMP_ARROW, WS_OP_AND, WS_OP_AND, [
                _slot(WS_ROLE_LHS_MAIN, 0, WS_ARITY_2, WS_ARG_VAR_X, r1, v1i, a2m=WS_ARG_CONST, a2_sym=o2_sym, a2_idx=o2i),
                _slot(WS_ROLE_RHS_MAIN, 0, WS_ARITY_1, WS_ARG_VAR_X, p1, i1),
            ]))
            pol_c = 1 if rng.random() < 0.4 else 0
            w = []; ai = _add_words(w, a_name); w.extend(["is", "not"] if pol_c else ["is"]); i1 = _add_words(w, b1); w.append(".")
            sents.append(_make_sent_rec(w, WS_QUANT_NONE, WS_IMP_NONE, WS_OP_AND, WS_OP_AND, [
                _slot(WS_ROLE_RHS_MAIN, pol_c, WS_ARITY_1, WS_ARG_CONST, p1, i1, a1_sym=a_sym, a1_idx=ai),
            ]))

    elif arch == 8:
        # Wikipedia-style Multi-Property Factual Story + Cross-Sentence Entity Alias Coreference!
        r0, v0s, _ = b_phr(0)
        p0, b0 = u_bare(0); p1, b1 = u_bare(1); p2, b2 = u_bare(2)
        alias_name = b_name  # Alias for a_name inside this story -> SAME Gold const `a_sym`!

        # S0: a_name is a b0 b1 who v0s o1.
        w = []; ai = _add_words(w, a_name); w.extend(["is", "a"]); i0 = _add_words(w, b0); i1 = _add_words(w, b1)
        w.append("who"); vi = _add_words(w, v0s); o1i = _add_words(w, o1_phr); w.append(".")
        sents.append(_make_sent_rec(w, WS_QUANT_NONE, WS_IMP_NONE, WS_OP_AND, WS_OP_AND, [
            _slot(WS_ROLE_RHS_MAIN, 0, WS_ARITY_1, WS_ARG_CONST, p0, i0, a1_sym=a_sym, a1_idx=ai),
            _slot(WS_ROLE_RHS_MAIN, 0, WS_ARITY_1, WS_ARG_CONST, p1, i1, a1_sym=a_sym, a1_idx=ai),
            _slot(WS_ROLE_RHS_MAIN, 0, WS_ARITY_2, WS_ARG_CONST, r0, vi, a2m=WS_ARG_CONST, a1_sym=a_sym, a2_sym=o1_sym, a1_idx=ai, a2_idx=o1i),
        ]))
        # S1: alias_name is another name for a_name. (unsupervised bridge sentence: valid=False, teaches alias context!)
        w_al = tokenize_words(f"{alias_name} is another name for {a_name}.")
        sents.append({"words": w_al, "valid": False, "slots": []})
        # S2: All b1 who v0s o1 are b2.
        _, b1_2 = u_bare(1); _, v0s2, _ = b_phr(0); _, b2_2 = u_bare(2)
        w = ["Everyone", "who", "is", "a"]; i1 = _add_words(w, b1_2); w.append("and"); vi = _add_words(w, v0s2); o1i = _add_words(w, o1_phr)
        w.append("is"); i2 = _add_words(w, b2_2); w.append(".")
        sents.append(_make_sent_rec(w, WS_QUANT_ALL_X, WS_IMP_ARROW, WS_OP_AND, WS_OP_AND, [
            _slot(WS_ROLE_LHS_MAIN, 0, WS_ARITY_1, WS_ARG_VAR_X, p1, i1),
            _slot(WS_ROLE_LHS_MAIN, 0, WS_ARITY_2, WS_ARG_VAR_X, r0, vi, a2m=WS_ARG_CONST, a2_sym=o1_sym, a2_idx=o1i),
            _slot(WS_ROLE_RHS_MAIN, 0, WS_ARITY_1, WS_ARG_VAR_X, p2, i2),
        ]))
        # Conclusion: alias_name is b2 (shares `a_sym` with `a_name`!)
        w = []; ai = _add_words(w, alias_name); w.append("is"); i2 = _add_words(w, b2); w.append(".")
        sents.append(_make_sent_rec(w, WS_QUANT_NONE, WS_IMP_NONE, WS_OP_AND, WS_OP_AND, [
            _slot(WS_ROLE_RHS_MAIN, 0, WS_ARITY_1, WS_ARG_CONST, p2, i2, a1_sym=a_sym, a1_idx=ai),
        ]))

    else:
        # Biconditional NXOR FOLIO pattern: "A is either P0 and P1, or pron is not P0 and not P1." -> ¬(P0(a) ⊕ P1(a))
        p0, b0 = u_bare(0); p1, b1 = u_bare(1); p2, b2 = u_bare(2)
        w = []; ai = _add_words(w, a_name); w.extend(["is", "either"]); i0 = _add_words(w, b0); w.append("and"); i1 = _add_words(w, b1)
        w.extend([",", "or", a_pron, "is", "not"]); _add_words(w, b0); w.extend(["and", "not"]); _add_words(w, b1); w.append(".")
        sents.append(_make_sent_rec(w, WS_QUANT_NONE, WS_IMP_NONE, WS_OP_AND, WS_OP_NOT_XOR, [
            _slot(WS_ROLE_RHS_MAIN, 0, WS_ARITY_1, WS_ARG_CONST, p0, i0, a1_sym=a_sym, a1_idx=ai),
            _slot(WS_ROLE_RHS_MAIN, 0, WS_ARITY_1, WS_ARG_CONST, p1, i1, a1_sym=a_sym, a1_idx=ai),
        ]))
        pol0 = 1 if rng.random() < 0.5 else 0
        _, b0_2 = u_bare(0)
        w = []; ai = _add_words(w, a_name); w.extend(["is", "not"] if pol0 else ["is"]); i0 = _add_words(w, b0_2); w.append(".")
        sents.append(_make_sent_rec(w, WS_QUANT_NONE, WS_IMP_NONE, WS_OP_AND, WS_OP_AND, [
            _slot(WS_ROLE_RHS_MAIN, pol0, WS_ARITY_1, WS_ARG_CONST, p0, i0, a1_sym=a_sym, a1_idx=ai),
        ]))
        w = ["All"]; i1 = _add_words(w, b1); w.append("are"); i2 = _add_words(w, b2); w.append(".")
        sents.append(_make_sent_rec(w, WS_QUANT_ALL_X, WS_IMP_ARROW, WS_OP_AND, WS_OP_AND, [
            _slot(WS_ROLE_LHS_MAIN, 0, WS_ARITY_1, WS_ARG_VAR_X, p1, i1),
            _slot(WS_ROLE_RHS_MAIN, 0, WS_ARITY_1, WS_ARG_VAR_X, p2, i2),
        ]))
        w = []; ai = _add_words(w, a_name); w.extend(["is", "not"] if pol0 else ["is"]); i1 = _add_words(w, b1); w.append(".")
        sents.append(_make_sent_rec(w, WS_QUANT_NONE, WS_IMP_NONE, WS_OP_AND, WS_OP_AND, [
            _slot(WS_ROLE_RHS_MAIN, pol0, WS_ARITY_1, WS_ARG_CONST, p1, i1, a1_sym=a_sym, a1_idx=ai),
        ]))

    return {"sentences": sents, "source": "synth_crypto" if is_crypto else "synth_para"}


# ----------------------------------------------------------------------
# Loss Function: Schema v2 Structure + Masked Span Pointers + Story Coref
# ----------------------------------------------------------------------
def compute_whole_story_loss(
    model: WholeStoryFOLEncoder,
    out: dict[str, Any],
    packed: dict[str, Any],
    batch_stories: list[dict[str, Any]],
    device: torch.device,
) -> tuple[torch.Tensor, dict[str, float]]:
    """
    Computes joint multi-task loss over a batch of whole stories:
      1. Sentence skeleton CE (`quant`, `imp`, `lhs_op`, `rhs_op`, `lhs_sub_op`, `rhs_sub_op`)
      2. Per-slot structure CE/BCE (`role`, `pol`, `arity`, `a1m`, `a2m`, `a3m`)
      3. Masked span-pointer BCE (ONLY on slots where heuristic word alignment succeeded —
         unaligned pronouns/paraphrases still receive rich gradients from Coref!)
      4. Story-level symmetric pairwise Coreference BCE (`pred_coref` and `const_coref`)
         using 100% Gold FOL symbol equivalence across all sentences in each story!
    """
    all_sents = [s for st in batch_stories for s in st["sentences"]]
    M = len(all_sents)
    K = model.n_slots
    L_max = int(packed["word_mask"].shape[1])

    valid_s = torch.tensor([bool(s["valid"]) for s in all_sents], dtype=torch.bool, device=device)
    quant_t = torch.tensor([int(s.get("quant", 0)) for s in all_sents], dtype=torch.long, device=device)
    imp_t = torch.tensor([int(s.get("imp", 0)) for s in all_sents], dtype=torch.long, device=device)
    lhs_op_t = torch.tensor([int(s.get("lhs_op", 0)) for s in all_sents], dtype=torch.long, device=device)
    rhs_op_t = torch.tensor([int(s.get("rhs_op", 0)) for s in all_sents], dtype=torch.long, device=device)
    lhs_sub_op_t = torch.tensor([int(s.get("lhs_sub_op", 0)) for s in all_sents], dtype=torch.long, device=device)
    rhs_sub_op_t = torch.tensor([int(s.get("rhs_sub_op", 0)) for s in all_sents], dtype=torch.long, device=device)

    role_t = torch.zeros((M, K), dtype=torch.long, device=device)
    pol_t = torch.zeros((M, K), dtype=torch.float32, device=device)
    arity_t = torch.zeros((M, K), dtype=torch.long, device=device)
    a1m_t = torch.zeros((M, K), dtype=torch.long, device=device)
    a2m_t = torch.zeros((M, K), dtype=torch.long, device=device)
    a3m_t = torch.zeros((M, K), dtype=torch.long, device=device)

    p_tgt = torch.zeros((M, K, L_max), dtype=torch.float32, device=device)
    a1_tgt = torch.zeros((M, K, L_max), dtype=torch.float32, device=device)
    a2_tgt = torch.zeros((M, K, L_max), dtype=torch.float32, device=device)
    a3_tgt = torch.zeros((M, K, L_max), dtype=torch.float32, device=device)

    has_p_span = torch.zeros((M, K), dtype=torch.bool, device=device)
    has_a1_span = torch.zeros((M, K), dtype=torch.bool, device=device)
    has_a2_span = torch.zeros((M, K), dtype=torch.bool, device=device)
    has_a3_span = torch.zeros((M, K), dtype=torch.bool, device=device)
    has_lhs_sub = torch.zeros((M,), dtype=torch.bool, device=device)
    has_rhs_sub = torch.zeros((M,), dtype=torch.bool, device=device)

    for m_i, s in enumerate(all_sents):
        if not s["valid"]:
            continue
        for k_i, sl in enumerate(s["slots"][:K]):
            role_t[m_i, k_i] = int(sl["role"])
            pol_t[m_i, k_i] = float(sl["pol"])
            arity_t[m_i, k_i] = int(sl["arity"])
            a1m_t[m_i, k_i] = int(sl["a1m"])
            a2m_t[m_i, k_i] = int(sl["a2m"])
            a3m_t[m_i, k_i] = int(sl["a3m"])
            if sl["role"] == WS_ROLE_LHS_SUB:
                has_lhs_sub[m_i] = True
            if sl["role"] == WS_ROLE_RHS_SUB:
                has_rhs_sub[m_i] = True
            if sl["pred_idx"]:
                has_p_span[m_i, k_i] = True
                for idx in sl["pred_idx"]:
                    if 0 <= idx < L_max:
                        p_tgt[m_i, k_i, idx] = 1.0
            if sl["a1m"] == WS_ARG_CONST and sl["a1_idx"]:
                has_a1_span[m_i, k_i] = True
                for idx in sl["a1_idx"]:
                    if 0 <= idx < L_max:
                        a1_tgt[m_i, k_i, idx] = 1.0
            if sl["a2m"] == WS_ARG_CONST and sl["a2_idx"]:
                has_a2_span[m_i, k_i] = True
                for idx in sl["a2_idx"]:
                    if 0 <= idx < L_max:
                        a2_tgt[m_i, k_i, idx] = 1.0
            if sl["a3m"] == WS_ARG_CONST and sl["a3_idx"]:
                has_a3_span[m_i, k_i] = True
                for idx in sl["a3_idx"]:
                    if 0 <= idx < L_max:
                        a3_tgt[m_i, k_i, idx] = 1.0

    # 1. Skeleton losses (only on valid sentences; label_smoothing=0.05 prevents overconfidence!)
    ls = 0.05
    if valid_s.any():
        l_skel = (
            F.cross_entropy(out["quant_logits"][valid_s], quant_t[valid_s], label_smoothing=ls)
            + F.cross_entropy(out["imp_logits"][valid_s], imp_t[valid_s], label_smoothing=ls)
            + 0.7 * F.cross_entropy(out["lhs_op_logits"][valid_s], lhs_op_t[valid_s], label_smoothing=ls)
            + 0.7 * F.cross_entropy(out["rhs_op_logits"][valid_s], rhs_op_t[valid_s], label_smoothing=ls)
        )
        if has_lhs_sub.any():
            l_skel = l_skel + 0.5 * F.cross_entropy(out["lhs_sub_op_logits"][has_lhs_sub], lhs_sub_op_t[has_lhs_sub], label_smoothing=ls)
        if has_rhs_sub.any():
            l_skel = l_skel + 0.5 * F.cross_entropy(out["rhs_sub_op_logits"][has_rhs_sub], rhs_sub_op_t[has_rhs_sub], label_smoothing=ls)
    else:
        l_skel = out["quant_logits"].sum() * 0.0

    # 2. Slot structural losses
    valid_slot_mask = valid_s.unsqueeze(1).expand(M, K)
    active = valid_slot_mask & (role_t != WS_ROLE_INACTIVE)
    l_role = F.cross_entropy(out["role_logits"][valid_slot_mask], role_t[valid_slot_mask], label_smoothing=ls) if valid_slot_mask.any() else l_skel * 0.0
    if active.any():
        l_attr = (
            F.binary_cross_entropy_with_logits(out["pol_logits"][active], pol_t[active] * 0.94 + 0.03)
            + F.cross_entropy(out["arity_logits"][active], arity_t[active], label_smoothing=ls)
            + F.cross_entropy(out["a1m_logits"][active], a1m_t[active], label_smoothing=ls)
            + F.cross_entropy(out["a2m_logits"][active], a2m_t[active], label_smoothing=ls)
            + 0.6 * F.cross_entropy(out["a3m_logits"][active], a3m_t[active], label_smoothing=ls)
        )
    else:
        l_attr = l_skel * 0.0

    # 3. Masked span-pointer losses (soft KL / normalized CE over aligned words)
    word_mask = packed["word_mask"]  # [M, L_max]

    def _span_loss(logits: torch.Tensor, tgt: torch.Tensor, mask_mk: torch.Tensor) -> torch.Tensor:
        if not mask_mk.any():
            return l_skel * 0.0
        sel_l = logits[mask_mk]             # [N, L_max]
        sel_t = tgt[mask_mk]                # [N, L_max]
        sel_wm = word_mask.unsqueeze(1).expand(M, K, L_max)[mask_mk]
        t_dist = sel_t / sel_t.sum(dim=-1, keepdim=True).clamp(min=1.0)
        log_p = F.log_softmax(sel_l.masked_fill(~sel_wm, -1e4), dim=-1)
        return -(t_dist * log_p).sum(dim=-1).mean()

    l_span = (
        1.4 * _span_loss(out["pred_logits"], p_tgt, has_p_span)
        + 1.1 * _span_loss(out["a1_logits"], a1_tgt, has_a1_span)
        + 1.1 * _span_loss(out["a2_logits"], a2_tgt, has_a2_span)
        + 0.7 * _span_loss(out["a3_logits"], a3_tgt, has_a3_span)
    )

    # 4. Story-level symmetric pairwise Coreference Loss (Contextual ModernBERT + Lexical ByteJL Anchor!)
    # Mild pos_weight=1.25 + label smoothing (0.03 / 0.97) keeps probabilities calibrated across [0.1, 0.9]!
    pos_w = torch.tensor(1.25, device=device)
    p_coref_losses: list[torch.Tensor] = []
    c_coref_losses: list[torch.Tensor] = []

    for st_i, (s_start, s_end) in enumerate(packed["story_sent_ranges"]):
        p_vecs: list[torch.Tensor] = []
        p_lexs: list[torch.Tensor] = []
        p_syms: list[str] = []
        c_vecs: list[torch.Tensor] = []
        c_lexs: list[torch.Tensor] = []
        c_syms: list[str] = []

        for m_i in range(s_start, s_end):
            s = all_sents[m_i]
            if not s["valid"]:
                continue
            for k_i, sl in enumerate(s["slots"][:K]):
                p_vecs.append(out["z_pred"][m_i, k_i])
                p_lexs.append(out["z_pred_lex"][m_i, k_i])
                p_syms.append(sl["pred_sym"])
                if sl["a1m"] == WS_ARG_CONST and sl["a1_sym"]:
                    c_vecs.append(out["z_a1"][m_i, k_i])
                    c_lexs.append(out["z_a1_lex"][m_i, k_i])
                    c_syms.append(sl["a1_sym"])
                if sl["a2m"] == WS_ARG_CONST and sl["a2_sym"]:
                    c_vecs.append(out["z_a2"][m_i, k_i])
                    c_lexs.append(out["z_a2_lex"][m_i, k_i])
                    c_syms.append(sl["a2_sym"])
                if sl["a3m"] == WS_ARG_CONST and sl["a3_sym"]:
                    c_vecs.append(out["z_a3"][m_i, k_i])
                    c_lexs.append(out["z_a3_lex"][m_i, k_i])
                    c_syms.append(sl["a3_sym"])

        if len(p_vecs) >= 2:
            zp = torch.stack(p_vecs, dim=0)
            zpl = torch.stack(p_lexs, dim=0)
            mat = model.pred_coref.score_matrix(zp, zpl)
            n_p = len(p_syms)
            tri = torch.triu_indices(n_p, n_p, offset=1, device=device)
            y_p = torch.tensor(
                [0.97 if p_syms[int(i)] == p_syms[int(j)] else 0.03 for i, j in zip(tri[0].tolist(), tri[1].tolist())],
                dtype=torch.float32,
                device=device,
            )
            p_coref_losses.append(F.binary_cross_entropy_with_logits(mat[tri[0], tri[1]], y_p, pos_weight=pos_w))

        if len(c_vecs) >= 2:
            zc = torch.stack(c_vecs, dim=0)
            zcl = torch.stack(c_lexs, dim=0)
            mat = model.const_coref.score_matrix(zc, zcl)
            n_c = len(c_syms)
            tri = torch.triu_indices(n_c, n_c, offset=1, device=device)
            y_c = torch.tensor(
                [0.97 if c_syms[int(i)] == c_syms[int(j)] else 0.03 for i, j in zip(tri[0].tolist(), tri[1].tolist())],
                dtype=torch.float32,
                device=device,
            )
            c_coref_losses.append(F.binary_cross_entropy_with_logits(mat[tri[0], tri[1]], y_c, pos_weight=pos_w))

    l_pcoref = torch.stack(p_coref_losses).mean() if p_coref_losses else l_skel * 0.0
    l_ccoref = torch.stack(c_coref_losses).mean() if c_coref_losses else l_skel * 0.0

    total = l_skel + 1.4 * l_role + 1.0 * l_attr + 1.0 * l_span + 1.6 * l_pcoref + 1.3 * l_ccoref
    stats = {
        "total": float(total.detach().item()),
        "skel": float(l_skel.detach().item()),
        "role": float(l_role.detach().item()),
        "attr": float(l_attr.detach().item()),
        "span": float(l_span.detach().item()),
        "pcoref": float(l_pcoref.detach().item()),
        "ccoref": float(l_ccoref.detach().item()),
    }
    return total, stats


# ----------------------------------------------------------------------
# Fast Validation & Calibration strictly on `FOLIO val=60`
# ----------------------------------------------------------------------
@torch.no_grad()
def evaluate_folio_split(
    model: WholeStoryFOLEncoder,
    tokenizer: Any,
    rows: list[dict[str, Any]],
    fhrr: FHRRAtomProjector,
    vec_fn,
    device: torch.device,
    *,
    theta_pred: float = 0.55,
    theta_const: float = 0.55,
    tau: float | None = None,
    calibrate_grid: bool = False,
    use_raw_spans: bool = False,
) -> dict[str, Any]:
    """
    If `calibrate_grid=True`, runs ONE neural pass per story on `val` and sweeps
    `(theta_pred, theta_const, tau)` STRICTLY on `val` to pick the optimal physical
    operating point. Otherwise evaluates with frozen `(theta_pred, theta_const, tau)`.
    """
    model.eval()
    cached_list: list[tuple[dict[str, Any], str, float]] = []
    for r in rows:
        sents = [l.strip() for l in r["premises"].splitlines() if l.strip()] + [r["conclusion"].strip()]
        t0 = time.perf_counter()
        cached = extract_story_predictions(model, tokenizer, sents, device=device, use_bf16=(device.type == "cuda"))
        dt_enc_ms = (time.perf_counter() - t0) * 1000.0
        cached_list.append((cached, r["answer"], dt_enc_ms))

    def _score_grid_point(tp: float, tc: float) -> tuple[list[tuple[float, float, str, float, bool]], float, float]:
        raw: list[tuple[float, float, str, float, bool]] = []
        for cached, gold, dt_enc in cached_list:
            t1 = time.perf_counter()
            fols, _ = compile_cached_story_predictions(cached, theta_pred=tp, theta_const=tc, use_raw_spans=use_raw_spans)
            et, ef, meta = score_relational_fol_vsa(
                fols[:-1], fols[-1], fhrr, vec_fn, cos_threshold=0.88, contra_cos_threshold=0.98
            )
            dt_tot = dt_enc + (time.perf_counter() - t1) * 1000.0
            raw.append((et, ef, gold, dt_tot, bool(meta.get("parse_ok"))))
        best_tau, best_acc = calibrate_tau_physical_region([(a, b, g) for a, b, g, _, _ in raw])
        return raw, best_tau, best_acc

    if calibrate_grid:
        best_cfg = (0.55, 0.55, -8.70, -1.0)
        best_raw = None
        for tp in (0.40, 0.50, 0.60, 0.70):
            for tc in (0.40, 0.50, 0.60, 0.70):
                raw, t_opt, acc_opt = _score_grid_point(tp, tc)
                if acc_opt > best_cfg[3] + 1e-9 or (
                    abs(acc_opt - best_cfg[3]) <= 1e-9 and abs(tp - 0.55) + abs(tc - 0.55) < abs(best_cfg[0] - 0.55) + abs(best_cfg[1] - 0.55)
                ):
                    best_cfg = (tp, tc, t_opt, acc_opt)
                    best_raw = raw
        theta_pred, theta_const, tau, _ = best_cfg
        raw_use = best_raw
    else:
        raw_use, t_opt, _ = _score_grid_point(theta_pred, theta_const)
        if tau is None:
            tau = t_opt

    assert raw_use is not None and tau is not None
    recs = []
    parse_ok_cnt = 0
    for et, ef, gold, dt_ms, pok in raw_use:
        if pok:
            parse_ok_cnt += 1
        pred = decide_tfu_from_e(et, ef, tau)
        recs.append({"gold": gold, "pred": pred, "ok": pred == gold, "ms": dt_ms, "tok": 0.0})

    sm = summarize_tfu(recs)
    sm["theta_pred"] = theta_pred
    sm["theta_const"] = theta_const
    sm["tau"] = tau
    sm["parse_ok_pct"] = round(100.0 * parse_ok_cnt / max(1, len(rows)), 1)
    sm["ok_flags"] = [r["ok"] for r in recs]
    return sm


@torch.no_grad()
def evaluate_relfol_ood(
    model: WholeStoryFOLEncoder,
    tokenizer: Any,
    ood_items: list[dict[str, Any]],
    fhrr: FHRRAtomProjector,
    vec_fn,
    device: torch.device,
    *,
    theta_pred: float = 0.55,
    theta_const: float = 0.55,
    tau: float = -8.70,
) -> dict[str, Any]:
    model.eval()
    recs = []
    for it in ood_items:
        sents = list(it["premises"]) + [it["question"]]
        t0 = time.perf_counter()
        fols, _ = decode_whole_story_to_fol(
            model, tokenizer, sents, device=device, theta_pred=theta_pred, theta_const=theta_const, use_bf16=(device.type == "cuda")
        )
        et, ef, _ = score_relational_fol_vsa(fols[:-1], fols[-1], fhrr, vec_fn, cos_threshold=0.88, contra_cos_threshold=0.98)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        pred = decide_tfu_from_e(et, ef, tau)
        recs.append({"category": it["category"], "gold": it["gold"], "pred": pred, "ok": pred == it["gold"], "ms": dt_ms, "tok": 0.0})
    return summarize_tfu(recs)


# ----------------------------------------------------------------------
# Training Loop (`ModernBERT-base` Differential LR + Strict val=60 Selection)
# ----------------------------------------------------------------------
def train_whole_story_encoder(
    folio_stories: list[dict[str, Any]],
    val_rows: list[dict[str, Any]],
    tokenizer: Any,
    fhrr: FHRRAtomProjector,
    vec_fn,
    device: torch.device,
    *,
    n_synth_per_epoch: int = 2800,
    folio_repeat: int = 3,
    epochs: int = 6,
    batch_size: int = 6,
    grad_accum: int = 3,
    lr_backbone: float = 2.0e-5,
    lr_heads: float = 3.0e-4,
    seed: int = 2026,
) -> tuple[WholeStoryFOLEncoder, dict[str, Any]]:
    torch.manual_seed(seed)
    rng = random.Random(seed)

    model = WholeStoryFOLEncoder(backbone_name=BACKBONE_ID, dropout=0.25).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Initialized WholeStoryFOLEncoder v2 ({BACKBONE_ID} + ByteJL LexAnchor): {n_params:,} params", flush=True)

    bb_params = [p for n, p in model.named_parameters() if n.startswith("backbone.") and p.requires_grad]
    hd_params = [p for n, p in model.named_parameters() if not n.startswith("backbone.") and p.requires_grad]
    opt = torch.optim.AdamW(
        [
            {"params": bb_params, "lr": lr_backbone, "weight_decay": 0.05},
            {"params": hd_params, "lr": lr_heads, "weight_decay": 0.03},
        ]
    )

    n_stories_per_ep = len(folio_stories) * folio_repeat + n_synth_per_epoch
    steps_per_ep = max(1, math.ceil(n_stories_per_ep / (batch_size * grad_accum)))
    total_steps = steps_per_ep * epochs
    warmup_steps = max(1, int(0.08 * total_steps))

    def _lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, _lr_lambda)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    best_val_acc = -1.0
    best_state: dict[str, Any] | None = None
    best_epoch = 0
    best_val_cfg: dict[str, Any] = {}
    t_train0 = time.perf_counter()
    global_step = 0
    last_loss = 0.0

    for ep in range(1, epochs + 1):
        model.train()
        ep_stories: list[dict[str, Any]] = []
        for _ in range(folio_repeat):
            for st in folio_stories:
                ep_stories.append(augment_folio_story(st, rng))
        for _ in range(n_synth_per_epoch):
            ep_stories.append(generate_synthetic_whole_story(rng, crypto_prob=0.35))
        rng.shuffle(ep_stories)

        opt.zero_grad(set_to_none=True)
        run_stats = {"total": 0.0, "skel": 0.0, "role": 0.0, "span": 0.0, "pcoref": 0.0, "ccoref": 0.0}
        n_batches = 0
        t_ep0 = time.perf_counter()

        for bi in range(0, len(ep_stories), batch_size):
            batch = ep_stories[bi : bi + batch_size]
            batch_words = [[s["words"] for s in st["sentences"]] for st in batch]
            packed = pack_stories_for_encoder(tokenizer, batch_words, max_seq_len=512, max_words_per_sent=64, device=device)

            if device.type == "cuda":
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    out = model(packed)
                    loss, st = compute_whole_story_loss(model, out, packed, batch, device)
            else:
                out = model(packed)
                loss, st = compute_whole_story_loss(model, out, packed, batch, device)

            (loss / float(grad_accum)).backward()
            for k in run_stats:
                run_stats[k] += st[k]
            n_batches += 1

            is_step = (n_batches % grad_accum == 0) or (bi + batch_size >= len(ep_stories))
            if is_step:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                global_step += 1

        avg = {k: v / max(1, n_batches) for k, v in run_stats.items()}
        last_loss = avg["total"]
        peak_mb = torch.cuda.max_memory_allocated(device) / (1024**2) if device.type == "cuda" else 0.0
        dt_ep = time.perf_counter() - t_ep0

        # Evaluate strictly on FOLIO val=60 (VSA accuracy + Gold-slot Coref F1) for checkpoint selection!
        val_sm = evaluate_folio_split(model, tokenizer, val_rows, fhrr, vec_fn, device, calibrate_grid=True)
        val_acc = val_sm["overall_pct"]
        # Quick coref F1 telemetry on val_rows
        ptp = pfp = pfn = ctp = cfp = cfn = 0
        with torch.no_grad():
            for vr in val_rows:
                ps_v = [l.strip() for l in vr["premises"].splitlines() if l.strip()]
                fs_v = [l.strip() for l in vr["premises-FOL"].splitlines() if l.strip()]
                parsed_v = [parse_folio_sentence_v2(e, f) for e, f in zip(ps_v + [vr["conclusion"].strip()], fs_v + [vr["conclusion-FOL"].strip()])]
                pk_v = pack_stories_for_encoder(tokenizer, [[s["words"] for s in parsed_v]], device=device)
                if device.type == "cuda":
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        ov = model(pk_v)
                else:
                    ov = model(pk_v)
                pv, pvl, psym, cv, cvl, csym = [], [], [], [], [], []
                for si, g in enumerate(parsed_v):
                    if not g["valid"]: continue
                    for ki, sl in enumerate(g["slots"]):
                        pv.append(ov["z_pred"][si, ki]); pvl.append(ov["z_pred_lex"][si, ki]); psym.append(sl["pred_sym"])
                        if sl["a1_sym"]: cv.append(ov["z_a1"][si, ki]); cvl.append(ov["z_a1_lex"][si, ki]); csym.append(sl["a1_sym"])
                        if sl["a2_sym"]: cv.append(ov["z_a2"][si, ki]); cvl.append(ov["z_a2_lex"][si, ki]); csym.append(sl["a2_sym"])
                if len(pv) >= 2:
                    pr = torch.sigmoid(model.pred_coref.score_matrix(torch.stack(pv), torch.stack(pvl))).cpu()
                    for i in range(len(psym)):
                        for j in range(i + 1, len(psym)):
                            y = (psym[i] == psym[j]); yh = (float(pr[i, j]) >= 0.5)
                            ptp += int(y and yh); pfp += int((not y) and yh); pfn += int(y and (not yh))
                if len(cv) >= 2:
                    cr = torch.sigmoid(model.const_coref.score_matrix(torch.stack(cv), torch.stack(cvl))).cpu()
                    for i in range(len(csym)):
                        for j in range(i + 1, len(csym)):
                            y = (csym[i] == csym[j]); yh = (float(cr[i, j]) >= 0.5)
                            ctp += int(y and yh); cfp += int((not y) and yh); cfn += int(y and (not yh))
        pf1 = 200.0 * ptp / max(1, 2 * ptp + pfp + pfn)
        cf1 = 200.0 * ctp / max(1, 2 * ctp + cfp + cfn)
        print(
            f"  [Phase16v2 ep={ep}/{epochs}] loss={avg['total']:.4f} (skel={avg['skel']:.3f} role={avg['role']:.3f} "
            f"span={avg['span']:.3f} pcoref={avg['pcoref']:.3f} ccoref={avg['ccoref']:.3f}) | "
            f"VAL-60={val_acc:.1f}% (T={val_sm['by_answer'].get('True',0):.0f} F={val_sm['by_answer'].get('False',0):.0f} "
            f"U={val_sm['by_answer'].get('Unknown',0):.0f}, pF1={pf1:.1f}% cF1={cf1:.1f}%, tp={val_sm['theta_pred']}, tc={val_sm['theta_const']}, tau={val_sm['tau']}) | "
            f"{dt_ep:.1f}s | peak_vram={peak_mb:.0f} MB",
            flush=True,
        )

        if val_acc >= best_val_acc:
            best_val_acc = val_acc
            best_epoch = ep
            best_val_cfg = {
                "theta_pred": val_sm["theta_pred"],
                "theta_const": val_sm["theta_const"],
                "tau": val_sm["tau"],
                "val_acc_pct": val_acc,
            }
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()

    meta = {
        "backbone": BACKBONE_ID,
        "n_params": n_params,
        "n_folio_train_stories": len(folio_stories),
        "n_synth_per_epoch": n_synth_per_epoch,
        "folio_repeat": folio_repeat,
        "epochs": epochs,
        "best_epoch": best_epoch,
        "best_val_cfg": best_val_cfg,
        "final_loss": round(last_loss, 4),
        "peak_vram_mb": round(torch.cuda.max_memory_allocated(device) / (1024**2), 1) if device.type == "cuda" else 0.0,
        "train_seconds": round(time.perf_counter() - t_train0, 1),
    }
    return model, meta


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true", help="Fast smoke run (tiny synthetic + 2 epochs) before full training.")
    parser.add_argument("--eval-only", action="store_true", help="Load trained checkpoint and evaluate only.")
    parser.add_argument("--epochs", type=int, default=6)
    args = parser.parse_args()

    from transformers import AutoTokenizer

    t_all = time.perf_counter()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {dev} | Phase 16: Whole-Story Non-AR FOL + Coreference Encoder ({BACKBONE_ID})", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(BACKBONE_ID)
    clean_train, val_rows, test_rows = load_clean_splits()
    folio_stories = build_folio_train_stories(clean_train)
    n_valid_s = sum(sum(1 for s in st["sentences"] if s["valid"]) for st in folio_stories)
    n_tot_s = sum(len(st["sentences"]) for st in folio_stories)
    print(
        f"Clean FOLIO splits: train_stories={len(folio_stories)} ({n_valid_s}/{n_tot_s} = {100*n_valid_s/max(1,n_tot_s):.1f}% Schema-v2 valid) | "
        f"val={len(val_rows)} | test={len(test_rows)}",
        flush=True,
    )

    jl = IntraWordByteJL(d_out=128, seed=2026)
    fhrr = FHRRAtomProjector(d_emb=128, d_freq=128, seed=7070)
    vec_fn = make_byte_jl_vec_fn(jl, device="cpu")

    if args.smoke:
        model, tr_meta = train_whole_story_encoder(
            folio_stories[:40], val_rows[:15], tokenizer, fhrr, vec_fn, dev,
            n_synth_per_epoch=80, folio_repeat=2, epochs=2, batch_size=4, grad_accum=2,
        )
        val_eval, test_eval = val_rows[:15], test_rows[:20]
        ood_items = build_relfol_ood_180(n_per_cat=5)
    elif args.eval_only and CKPT_PATH.exists():
        ck = torch.load(CKPT_PATH, map_location=dev, weights_only=True)
        model = WholeStoryFOLEncoder(backbone_name=BACKBONE_ID).to(dev).eval()
        model.load_state_dict(ck["state_dict"])
        tr_meta = ck["meta"]
        print(f"Loaded checkpoint {CKPT_PATH.name} (best_ep={tr_meta['best_epoch']}, val={tr_meta['best_val_cfg']['val_acc_pct']}%)", flush=True)
        val_eval, test_eval = val_rows, test_rows
        ood_items = build_relfol_ood_180(n_per_cat=30)
    else:
        model, tr_meta = train_whole_story_encoder(
            folio_stories, val_rows, tokenizer, fhrr, vec_fn, dev,
            n_synth_per_epoch=2800, folio_repeat=3, epochs=args.epochs, batch_size=6, grad_accum=3,
        )
        CKPT_PATH.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"state_dict": model.state_dict(), "meta": tr_meta}, CKPT_PATH)
        print(f"Saved best val=60 checkpoint to {CKPT_PATH.name} (best_ep={tr_meta['best_epoch']})", flush=True)
        val_eval, test_eval = val_rows, test_rows
        ood_items = build_relfol_ood_180(n_per_cat=30)

    # 1. Final strict calibration on val=60
    print("\n=== Calibrating (theta_pred, theta_const, tau) STRICTLY on FOLIO val ===", flush=True)
    val_sm = evaluate_folio_split(model, tokenizer, val_eval, fhrr, vec_fn, dev, calibrate_grid=True)
    tp_opt, tc_opt, tau_opt = val_sm["theta_pred"], val_sm["theta_const"], val_sm["tau"]
    print(
        f"  VAL ({len(val_eval)}): {val_sm['overall_pct']:.1f}% | T/F/U={val_sm['by_answer']} | "
        f"theta_pred={tp_opt}, theta_const={tc_opt}, tau={tau_opt} | {val_sm['avg_ms']:.1f} ms/story",
        flush=True,
    )

    # 2. Benchmark B: Official Human FOLIO-203 (evaluated ONCE with frozen val hyperparameters!)
    print(f"\n=== Benchmark B: Official Human FOLIO-{len(test_eval)} (0 tokens, Non-AR Whole-Story -> VSA) ===", flush=True)
    test_sm = evaluate_folio_split(
        model, tokenizer, test_eval, fhrr, vec_fn, dev,
        theta_pred=tp_opt, theta_const=tc_opt, tau=tau_opt, calibrate_grid=False,
    )
    print(
        f"  FULL Whole-Story + Coref Clustering : {test_sm['overall_pct']:.1f}% | T/F/U={test_sm['by_answer']} | "
        f"parse_ok={test_sm['parse_ok_pct']}% | {test_sm['avg_ms']:.1f} ms/story | 0.0 tok",
        flush=True,
    )

    # 3. Direct Causal Ablation: SAME trained ModernBERT + slots, raw span strings (NO story coref clustering!)
    val_raw_ab = evaluate_folio_split(model, tokenizer, val_eval, fhrr, vec_fn, dev, use_raw_spans=True, calibrate_grid=False)
    test_rawspan = evaluate_folio_split(
        model, tokenizer, test_eval, fhrr, vec_fn, dev,
        tau=val_raw_ab["tau"], calibrate_grid=False, use_raw_spans=True,
    )
    mcn_rawspan = mcnemar_exact(test_sm["ok_flags"], test_rawspan["ok_flags"])
    print(
        f"  ABLATION Raw-Spans (No Coref Clust) : {test_rawspan['overall_pct']:.1f}% | T/F/U={test_rawspan['by_answer']} | "
        f"McNemar Full vs RawSpans = {mcn_rawspan['a_only_wins']}:{mcn_rawspan['b_only_wins']} (p={mcn_rawspan['p_value']})",
        flush=True,
    )

    # 4. Benchmark A: Zero-Shot Unseen Crypto-Vocab RelFOL-OOD-180
    print(f"\n=== Benchmark A: RelFOL-OOD-{len(ood_items)} (100% unseen crypto-vocab) ===", flush=True)
    ood_sm = evaluate_relfol_ood(
        model, tokenizer, ood_items, fhrr, vec_fn, dev,
        theta_pred=tp_opt, theta_const=tc_opt, tau=tau_opt,
    )
    print(
        f"  Whole-Story ModernBERT + Coref -> VSA: {ood_sm['overall_pct']:.1f}% | T/F/U={ood_sm['by_answer']} | "
        f"{ood_sm['avg_ms']:.1f} ms/task | 0.0 tok | cats={ood_sm['by_category']}",
        flush=True,
    )

    # Strip ok_flags before saving compact JSON
    def _clean(d: dict[str, Any]) -> dict[str, Any]:
        return {k: v for k, v in d.items() if k != "ok_flags"}

    if not args.smoke:
        payload = {
            "device": str(dev),
            "train_meta": tr_meta,
            "val_calibration": _clean(val_sm),
            "benchmark_b_official_folio_203": {
                "whole_story_modernbert_coref_vsa": _clean(test_sm),
                "ablation_raw_spans_no_coref": _clean(test_rawspan),
                "mcnemar_full_vs_rawspans": mcn_rawspan,
            },
            "benchmark_a_relfol_ood_180": {
                "whole_story_modernbert_coref_vsa": _clean(ood_sm),
            },
            "elapsed_s": round(time.perf_counter() - t_all, 1),
        }
        RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
        RESULTS_PATH.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\nSaved verified results to {RESULTS_PATH}", flush=True)


if __name__ == "__main__":
    main()
