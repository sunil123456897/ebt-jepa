"""
Phase 11 — Brick 1: Standalone Non-Autoregressive `ByteSpanVSAEncoder` (~15M, 0% LLM, <5 ms/task)
(`experiments/phase11_brick1_span_vsa_encoder.py`):

Replaces the external `Qwen2.5-3B` System-1 parser completely with a standalone ~15M-parameter
non-autoregressive Byte-CNN + Bidirectional Transformer + Parallel Slot-Pointer Encoder trained
from scratch (`0` pretrained LLM weights, `0` BPE, `0` autoregressive token generation!).

Strict Anti-Memorization & OOD Generalization Exam:
  Trains and evaluates TWO models on frozen `ProofWriter-510` (`val=60`, `test=510`, `0` theory
  overlap with `train`) + a synthetic **Random-OOD-Entities/Predicates Swap** stress test:

  1. **`Brick1-ZeroShot` (trained ONLY on `Standard train` + on-the-fly Lexical OOD Replacement):**
     - `0` examples of `BirdsElec_OOD` in train
     - `0` examples of `NatLang_Prose` in train
     - `0` examples of unseen OOD crypto-entities (`Zorv-9X`, `Ксенон-77`, etc.)
     - Tested on: `Standard`, `Random-OOD-Swap`, `BirdsElec_OOD` (Zero-Shot), `NatLang` (Zero-Shot).

  2. **`Brick1-MultiStyle` (trained on `Standard train` + `NatLang train` + Lexical OOD Replacement):**
     - STILL `0` examples of `BirdsElec_OOD` in train!
     - STILL `0` examples of unseen OOD crypto-entities in train!
     - STILL `0%` external LLM (`~15M` params vs `3,000M` `Qwen2.5-3B` — 200x smaller, >100x faster!).
     - Benchmarked head-to-head on full `ProofWriter-510` (`Standard`, `BirdsElec_OOD`, `NatLang`)
       and `Random-OOD-Swap` against `Qwen2.5-3B 4-shot CoT (51.0%)` and `Qwen2.5-3B + VSA (73.3%)`.

Usage:
  python -X utf8 -u experiments/phase11_brick1_span_vsa_encoder.py --smoke
  python -X utf8 -u experiments/phase11_brick1_span_vsa_encoder.py
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import random
import re
import sys
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "experiments") not in sys.path:
    sys.path.insert(0, str(ROOT / "experiments"))

from ebt_jepa import (
    ByteSpanVSAEncoder,
    FHRRAtomProjector,
    IntraWordByteJL,
    encode_word_bytes_batch,
    extract_vector_slots_from_batch,
    solve_vector_episode_zero_llm,
    tokenize_words,
)
from ebt_jepa.grounding import split_sentences
from ebt_jepa.slot_encoder import N_SLOTS, SUBJ_PREV_ENT, SUBJ_SPAN, SUBJ_VAR_X
from phase8a_fair_audit import mcnemar_exact_p
from phase8a_proofwriter_500 import DATA_PATH, RESULTS_DIR, eval_table_row

VAR_WORDS = {"someone", "something", "it", "they", "them", "people", "things", "folks", "individuals", "person", "one", "somebody", "anyone", "everyone"}
GRAMMAR_WORDS = {
    "if", "then", "and", "or", "not", "is", "are", "was", "were", "be", "been", "being",
    "does", "do", "did", "has", "have", "had", "all", "every", "any", "some", "no", "never",
    "cannot", "can't", "isn't", "aren't", "doesn't", "don't", "the", "a", "an", "that", "who",
    "which", "when", "while", "because", "although", "though", "even", "also", "very", "quite",
    "often", "always", "sometimes", "rather", "seems", "said", "to", "in", "on", "at", "of",
    "with", "from", "by", "for", "as", "but", "yet", "will", "would", "can", "may", "might",
    "surely", "probably", "well", "too", "both", "neither", "nor", "either", "about", "through",
    "he", "she", "his", "her", "their", "he's", "she's", "they're", "there", "here",
} | VAR_WORDS


@dataclass
class LabeledSentence:
    words: list[str]
    is_rule: int                         # 0 = FACT(s), 1 = RULE
    slot_active: list[int]               # len 4
    slot_subj_mode: list[int]            # len 4 in {SUBJ_SPAN, SUBJ_VAR_X, SUBJ_PREV_ENT}
    slot_pol: list[int]                  # len 4 in {0=AFF, 1=NEG}
    subj_masks: list[list[int]]          # 4 x len(words)
    pred_masks: list[list[int]]          # 4 x len(words)
    source: str = "standard"


# ==================== ZERO-LLM DETERMINISTIC SPAN LABELERS (TRAIN ONLY) ====================

def _find_subseq(words_low: list[str], target: list[str], start: int = 0) -> list[int]:
    if not target:
        return []
    n = len(target)
    for i in range(start, len(words_low) - n + 1):
        if words_low[i : i + n] == target:
            return list(range(i, i + n))
    return []


def _parse_simple_clause_spans(
    ws: list[str],
    offset: int,
    *,
    default_subj_mode: int | None = None,
    default_subj_idxs: list[int] | None = None,
) -> list[tuple[int, list[int], list[int], int]]:
    """
    Parses a Standard ProofWriter atomic clause into `[(subj_mode, subj_idxs, pred_idxs, pol), ...]`.
    Handles:
      - `The cat is [not] big` / `Erin is [not] round and cold`
      - `The bear [does not] visit[s] the dog`
      - `someone is [not] round and cold`
    """
    low = [w.lower() for w in ws]
    L = len(ws)
    if L < 2:
        return []

    # Case 1: copula `is` / `are`
    cop_i = -1
    for i, w in enumerate(low):
        if w in {"is", "are"} and i >= 1:
            cop_i = i
            break
    if cop_i != -1:
        subj_toks = low[:cop_i]
        subj_idxs = [offset + i for i in range(cop_i)]
        if len(subj_toks) == 1 and subj_toks[0] in VAR_WORDS:
            s_mode, s_idxs = SUBJ_VAR_X, []
        elif len(subj_toks) == 1 and subj_toks[0] in {"he", "she"}:
            s_mode, s_idxs = SUBJ_PREV_ENT, []
        else:
            s_mode, s_idxs = SUBJ_SPAN, subj_idxs

        rhs_start = cop_i + 1
        pol = 0
        if rhs_start < L and low[rhs_start] == "not":
            pol = 1
            rhs_start += 1
        # Split conjunctive adjectives after `is/are`: e.g. "round and cold" or "green, red and blue"
        rhs_indices = [offset + i for i in range(rhs_start, L) if low[i] not in {".", ",", ";", "!", "?"}]
        if not rhs_indices:
            return []
        # Check for conjunction inside adjective list (`is round and cold`)
        out = []
        cur: list[int] = []
        cur_pol = pol
        i = rhs_start
        while i < L:
            wl = low[i]
            if wl in {",", "and"}:
                if cur:
                    out.append((s_mode, s_idxs, cur, cur_pol))
                    cur = []
                    cur_pol = 0
                i += 1
                if i < L and low[i] == "not":
                    cur_pol = 1
                    i += 1
                continue
            if wl not in {".", ";", "!", "?"}:
                cur.append(offset + i)
            i += 1
        if cur:
            out.append((s_mode, s_idxs, cur, cur_pol))
        return out

    # Case 2: negated verb `does not <verb> ...` / `do not <verb> ...`
    for i in range(1, L - 1):
        if low[i] in {"does", "do"} and low[i + 1] == "not":
            subj_toks = low[:i]
            s_mode = SUBJ_VAR_X if (len(subj_toks) == 1 and subj_toks[0] in VAR_WORDS) else SUBJ_SPAN
            s_idxs = [] if s_mode == SUBJ_VAR_X else [offset + j for j in range(i)]
            p_idxs = [offset + j for j in range(i + 2, L) if low[j] not in {".", ",", ";", "!", "?"}]
            return [(s_mode, s_idxs, p_idxs, 1)] if p_idxs else []

    # Case 3: affirmative verb `<Subj> <verb> <Obj>` (in Standard: `The bear visits the dog` or `someone chases the cow`)
    # Subject is either 1 word (`Erin`/`someone`/`they`) or `the <noun>` (or `the <adj> <noun>` if `bald eagle`!)
    if low[0] in VAR_WORDS:
        s_mode, s_idxs, v_start = SUBJ_VAR_X, [], 1
    elif low[0] == "the":
        # Check 2-word entity like `the bald eagle` (when word[2] is a noun before a verb, i.e., len >= 5)
        if L >= 5 and low[1] == "bald" and low[2] == "eagle":
            s_mode, s_idxs, v_start = SUBJ_SPAN, [offset, offset + 1, offset + 2], 3
        else:
            s_mode, s_idxs, v_start = SUBJ_SPAN, [offset, offset + 1], 2
    else:
        s_mode, s_idxs, v_start = SUBJ_SPAN, [offset], 1

    p_idxs = [offset + j for j in range(v_start, L) if low[j] not in {".", ",", ";", "!", "?"}]
    if not p_idxs:
        if default_subj_mode is not None:
            # Bare predicate continuation like `... and cold` inside `If someone is round and cold`
            p_all = [offset + j for j in range(L) if low[j] not in {".", ",", ";", "!", "?", "not"}]
            pol = 1 if "not" in low else 0
            return [(default_subj_mode, list(default_subj_idxs or []), p_all, pol)] if p_all else []
        return []
    return [(s_mode, s_idxs, p_idxs, 0)]


def label_standard_sentence(sentence: str) -> LabeledSentence | None:
    """Zero-LLM exact span labeler for ProofWriter Standard facts, questions, and Horn rules."""
    ws = tokenize_words(sentence)
    if len(ws) < 3:
        return None
    low = [w.lower() for w in ws]
    L = len(ws)

    def _pack(is_rule: int, items: list[tuple[int, list[int], list[int], int]]) -> LabeledSentence | None:
        if not items:
            return None
        s_act = [0] * N_SLOTS
        s_mode = [SUBJ_SPAN] * N_SLOTS
        s_pol = [0] * N_SLOTS
        s_masks = [[0] * L for _ in range(N_SLOTS)]
        p_masks = [[0] * L for _ in range(N_SLOTS)]

        if is_rule:
            if len(items) < 2 or len(items) > N_SLOTS:
                return None
            prems, concl = items[:-1], items[-1]
            # Place premises in slots 0..len(prems)-1 and conclusion ALWAYS in slot 3
            placements = list(enumerate(prems)) + [(N_SLOTS - 1, concl)]
        else:
            placements = list(enumerate(items[:N_SLOTS]))

        for k, (mode, s_ix, p_ix, pol) in placements:
            if not p_ix or (mode == SUBJ_SPAN and not s_ix):
                return None
            s_act[k] = 1
            s_mode[k] = mode
            s_pol[k] = pol
            for ix in s_ix:
                if 0 <= ix < L:
                    s_masks[k][ix] = 1
            for ix in p_ix:
                if 0 <= ix < L:
                    p_masks[k][ix] = 1
        return LabeledSentence(ws, is_rule, s_act, s_mode, s_pol, s_masks, p_masks, source="standard")

    # Pattern A: `If <LHS> then <RHS>`
    if low[0] == "if" and "then" in low:
        then_i = low.index("then")
        lhs_ws = ws[1:then_i]
        rhs_ws = ws[then_i + 1 :]
        # Split LHS by top-level `and`
        clauses: list[tuple[int, list[str]]] = []
        cur_start = 1
        for i in range(1, then_i):
            if low[i] == "and":
                clauses.append((cur_start, ws[cur_start:i]))
                cur_start = i + 1
        clauses.append((cur_start, ws[cur_start:then_i]))

        prem_items: list[tuple[int, list[int], list[int], int]] = []
        last_sm, last_si = None, None
        for c_off, c_ws in clauses:
            c_low = [w.lower() for w in c_ws]
            if len(c_ws) <= 2 and last_sm is not None and "is" not in c_low and "are" not in c_low:
                # Shorthand like `If someone is round and cold` or `and not cold`
                pol = 1 if "not" in c_low else 0
                p_ix = [c_off + j for j in range(len(c_ws)) if c_low[j] not in {"not", ",", "."}]
                if p_ix:
                    prem_items.append((last_sm, list(last_si or []), p_ix, pol))
            else:
                parsed = _parse_simple_clause_spans(c_ws, c_off)
                if not parsed:
                    return None
                for it in parsed:
                    prem_items.append(it)
                    last_sm, last_si = it[0], it[1]

        concl_items = _parse_simple_clause_spans(rhs_ws, then_i + 1)
        if not prem_items or len(concl_items) != 1:
            return None
        return _pack(1, prem_items[:3] + concl_items)

    # Pattern B: `All <adj> [and <adj>] people/things are [not] <adj>` OR `<Adj>, <adj> people/things are [not] <adj>`
    if "are" in low and any(w in low[: low.index("are")] for w in ("people", "things", "all")):
        are_i = low.index("are")
        lhs_start = 1 if low[0] == "all" else 0
        lhs_end = are_i
        while lhs_end > lhs_start and low[lhs_end - 1] in {"people", "things", ",", "."}:
            lhs_end -= 1
        prem_items = []
        i = lhs_start
        while i < lhs_end:
            wl = low[i]
            if wl in {",", "and", "people", "things"}:
                i += 1
                continue
            pol = 0
            if wl == "not" and i + 1 < lhs_end:
                pol = 1
                i += 1
            prem_items.append((SUBJ_VAR_X, [], [i], pol))
            i += 1
        r_start = are_i + 1
        c_pol = 0
        if r_start < L and low[r_start] == "not":
            c_pol = 1
            r_start += 1
        c_ix = [j for j in range(r_start, L) if low[j] not in {".", ",", ";", "!", "?"}]
        if prem_items and c_ix:
            return _pack(1, prem_items[:3] + [(SUBJ_VAR_X, [], c_ix, c_pol)])

    # Pattern C: Simple fact / question
    fact_items = _parse_simple_clause_spans(ws, 0)
    if fact_items:
        return _pack(0, fact_items)
    return None


def label_natlang_theory_from_proofs(theory: str, all_proofs: str) -> list[LabeledSentence]:
    """
    Zero-LLM span extraction for `NatLang` train theories using official `@0:` facts and
    proof-derived canonical traits (strictly on train split, 0 LLM calls!).
    """
    # Extract canonical (entity_lower, trait_lower, pol) from `@0:` section of allProofs
    m0 = re.search(r"@0:\s*(.+?)(?:@\d+:|$)", all_proofs)
    if not m0:
        return []
    fact_chunk = m0.group(1)
    # Matches `Dave is blue.[(triple2)]` or `Dave is not cold.[(triple1)]`
    canon_facts: list[tuple[str, str, int]] = []
    ent_traits: dict[str, list[tuple[str, int]]] = {}
    all_traits: set[str] = set()
    for fm in re.finditer(r"([A-Z][a-z]+)\s+is\s+(not\s+)?([a-z]+)\.", fact_chunk):
        ent = fm.group(1).lower()
        pol = 1 if fm.group(2) else 0
        trait = fm.group(3).lower()
        canon_facts.append((ent, trait, pol))
        ent_traits.setdefault(ent, []).append((trait, pol))
        all_traits.add(trait)
    # Also collect any derived traits in @1..@5 so rule conclusions are known
    for fm in re.finditer(r"[A-Z][a-z]+\s+is\s+(?:not\s+)?([a-z]+)\.", all_proofs):
        all_traits.add(fm.group(1).lower())

    known_ents = set(ent_traits.keys())
    if not known_ents or not all_traits:
        return []

    labeled: list[LabeledSentence] = []
    sents = split_sentences(theory)
    last_ent: str | None = None

    for s in sents:
        ws = tokenize_words(s)
        if len(ws) < 3:
            continue
        low = [w.lower() for w in ws]
        L = len(ws)

        # Find named entities in this sentence
        ent_hits = [(i, low[i]) for i in range(L) if low[i] in known_ents]
        trait_hits = [(i, low[i]) for i in range(L) if low[i] in all_traits]

        if ent_hits and trait_hits:
            # Fact sentence about a concrete named entity!
            ent_pos, ent_name = ent_hits[0]
            last_ent = ent_name
            valid_map = dict(ent_traits.get(ent_name, []))
            items = []
            seen_t = set()
            for t_pos, t_w in trait_hits:
                if t_w in valid_map and t_w not in seen_t:
                    seen_t.add(t_w)
                    items.append((SUBJ_SPAN, [ent_pos], [t_pos], valid_map[t_w]))
            if 1 <= len(items) <= N_SLOTS:
                s_act = [0] * N_SLOTS; s_mode = [SUBJ_SPAN] * N_SLOTS; s_pol = [0] * N_SLOTS
                sm = [[0] * L for _ in range(N_SLOTS)]; pm = [[0] * L for _ in range(N_SLOTS)]
                for k, (md, si, pi, po) in enumerate(items):
                    s_act[k] = 1; s_mode[k] = md; s_pol[k] = po
                    for ix in si: sm[k][ix] = 1
                    for ix in pi: pm[k][ix] = 1
                labeled.append(LabeledSentence(ws, 0, s_act, s_mode, s_pol, sm, pm, source="natlang"))
        elif not ent_hits and last_ent is not None and any(w in low for w in ("he", "she", "he's", "she's", "his", "her")) and trait_hits:
            # Coreferent fact sentence (`People say he is nice for having a round shape.`)
            valid_map = dict(ent_traits.get(last_ent, []))
            items = []
            seen_t = set()
            for t_pos, t_w in trait_hits:
                if t_w in valid_map and t_w not in seen_t:
                    seen_t.add(t_w)
                    items.append((SUBJ_PREV_ENT, [], [t_pos], valid_map[t_w]))
            if 1 <= len(items) <= N_SLOTS:
                s_act = [0] * N_SLOTS; s_mode = [SUBJ_SPAN] * N_SLOTS; s_pol = [0] * N_SLOTS
                sm = [[0] * L for _ in range(N_SLOTS)]; pm = [[0] * L for _ in range(N_SLOTS)]
                for k, (md, _, pi, po) in enumerate(items):
                    s_act[k] = 1; s_mode[k] = md; s_pol[k] = po
                    for ix in pi: pm[k][ix] = 1
                labeled.append(LabeledSentence(ws, 0, s_act, s_mode, s_pol, sm, pm, source="natlang"))
        elif not ent_hits and len(trait_hits) >= 2 and len(trait_hits) <= N_SLOTS:
            # NatLang universal rule: last trait is conclusion, preceding traits are premises!
            # Check explicit negation within 2 tokens before each trait
            def _local_pol(pos: int) -> int:
                window = low[max(0, pos - 3) : pos]
                return 1 if any(w in {"not", "never", "isn't", "aren't", "no"} for w in window) else 0

            # Avoid ambiguous dual-conclusion sentences ("then they are young and probably kind")
            if "then" in low:
                ti = low.index("then")
                rhs_traits = [t for t in trait_hits if t[0] > ti]
                lhs_traits = [t for t in trait_hits if t[0] < ti]
                if len(rhs_traits) != 1 or not (1 <= len(lhs_traits) <= 3):
                    continue
                prems_t, concl_t = lhs_traits, rhs_traits[0]
            else:
                prems_t, concl_t = trait_hits[:-1], trait_hits[-1]
                if not (1 <= len(prems_t) <= 3):
                    continue
            s_act = [0] * N_SLOTS; s_mode = [SUBJ_SPAN] * N_SLOTS; s_pol = [0] * N_SLOTS
            sm = [[0] * L for _ in range(N_SLOTS)]; pm = [[0] * L for _ in range(N_SLOTS)]
            for k, (tp, _) in enumerate(prems_t):
                s_act[k] = 1; s_mode[k] = SUBJ_VAR_X; s_pol[k] = _local_pol(tp); pm[k][tp] = 1
            s_act[N_SLOTS - 1] = 1; s_mode[N_SLOTS - 1] = SUBJ_VAR_X; s_pol[N_SLOTS - 1] = _local_pol(concl_t[0]); pm[N_SLOTS - 1][concl_t[0]] = 1
            labeled.append(LabeledSentence(ws, 1, s_act, s_mode, s_pol, sm, pm, source="natlang"))
    return labeled


# ==================== LEXICAL OOD AUGMENTATION (ANTI-MEMORIZATION ENGINE) ====================

_SYLLABLES = ["zor", "vel", "kran", "tix", "lum", "bex", "dar", "fin", "gor", "hel", "jak", "mir", "nov", "pax", "qor", "ren", "sol", "tal", "vok", "wex", "xen", "yul", "zen"]


def _rand_ood_word(rng: random.Random, *, capitalize: bool = False, verb_s: bool = False) -> str:
    w = rng.choice(_SYLLABLES) + rng.choice(_SYLLABLES)
    if rng.random() < 0.25:
        w = f"{w}-{rng.randint(1, 99)}"
    elif verb_s:
        w = w + "s"
    if capitalize:
        w = w[0].upper() + w[1:]
    return w


def augment_lexical_ood(ex: LabeledSentence, rng: random.Random, p_replace: float = 0.65) -> LabeledSentence:
    """
    Replaces content words with random unseen OOD pseudo-words (and occasionally expands 1-word
    nouns into 2-word OOD noun phrases like `the <w1> <w2>` matching `the light bulb` without ever
    seeing `birds-electricity`!), forcing the encoder to learn pure compositional grammar!
    """
    if rng.random() > p_replace:
        return ex

    word_map: dict[str, str] = {}
    new_words: list[str] = []
    # Track mapping from old token index -> list of new token indices
    idx_map: list[list[int]] = []

    for i, w in enumerate(ex.words):
        wl = w.lower()
        if wl in GRAMMAR_WORDS or not any(ch.isalpha() for ch in w):
            idx_map.append([len(new_words)])
            new_words.append(w)
            continue

        # Check if this word is part of a subject or predicate span
        in_subj = any(ex.subj_masks[k][i] == 1 for k in range(N_SLOTS))
        in_pred = any(ex.pred_masks[k][i] == 1 for k in range(N_SLOTS))
        if wl not in word_map:
            is_cap = w[0].isupper() and i > 0
            is_3sg = wl.endswith("s") and len(wl) > 3 and not wl.endswith("ss") and in_pred and not in_subj
            rep = _rand_ood_word(rng, capitalize=is_cap, verb_s=is_3sg)
            # 25% chance: turn a singular noun after `the` into a 2-word OOD compound (`the zorvel kranbex`)
            if in_subj and i > 0 and ex.words[i - 1].lower() == "the" and rng.random() < 0.25:
                rep = rep + " " + _rand_ood_word(rng)
            # 20% chance: add a general English preposition after a predicate verb (`<verb> through/across`)
            if is_3sg and rng.random() < 0.20:
                rep = rep + " " + rng.choice(["through", "over", "across", "near"])
            word_map[wl] = rep

        rep_parts = word_map[wl].split()
        start_new = len(new_words)
        new_words.extend(rep_parts)
        idx_map.append(list(range(start_new, len(new_words))))

    L2 = len(new_words)
    if L2 > 64:
        return ex
    new_sm = [[0] * L2 for _ in range(N_SLOTS)]
    new_pm = [[0] * L2 for _ in range(N_SLOTS)]
    for k in range(N_SLOTS):
        for old_i in range(len(ex.words)):
            if ex.subj_masks[k][old_i]:
                for ni in idx_map[old_i]:
                    new_sm[k][ni] = 1
            if ex.pred_masks[k][old_i]:
                for ni in idx_map[old_i]:
                    new_pm[k][ni] = 1

    return LabeledSentence(
        words=new_words,
        is_rule=ex.is_rule,
        slot_active=ex.slot_active,
        slot_subj_mode=ex.slot_subj_mode,
        slot_pol=ex.slot_pol,
        subj_masks=new_sm,
        pred_masks=new_pm,
        source=ex.source,
    )


def build_training_corpus(
    val_theories: set[str],
    test_theories: set[str],
    *,
    include_natlang: bool,
    max_std_sents: int = 18000,
    max_nat_sents: int = 18000,
) -> list[LabeledSentence]:
    """Extracts 0-LLM labeled sentences strictly from `tasksource/proofwriter` train (0 overlap with val/test, 0 birds-electricity)."""
    ds_tr = load_dataset("tasksource/proofwriter", split="train")
    forbidden_th = val_theories | test_theories

    std_examples: list[LabeledSentence] = []
    seen_std: set[str] = set()
    nat_examples: list[LabeledSentence] = []
    seen_nat_th: set[str] = set()

    for r in ds_tr:
        cfg = r["config"]
        assert cfg != "birds-electricity", "birds-electricity must NEVER enter train!"
        th = r["theory"].strip()
        if th in forbidden_th:
            continue

        if cfg in {"depth-0", "depth-1", "depth-2", "depth-3", "depth-5", "depth-3ext"}:
            if len(std_examples) < max_std_sents:
                for s in split_sentences(th) + [r["question"].strip()]:
                    if s and s not in seen_std:
                        seen_std.add(s)
                        lab = label_standard_sentence(s)
                        if lab is not None:
                            std_examples.append(lab)
                            if len(std_examples) >= max_std_sents:
                                break
        elif include_natlang and cfg in {"NatLang", "depth-3ext-NatLang"}:
            if len(nat_examples) < max_nat_sents and th not in seen_nat_th:
                seen_nat_th.add(th)
                labs = label_natlang_theory_from_proofs(th, r["allProofs"])
                nat_examples.extend(labs)

        if len(std_examples) >= max_std_sents and (not include_natlang or len(nat_examples) >= max_nat_sents):
            break

    print(f"  [Corpus include_natlang={include_natlang}] Standard={len(std_examples)}, NatLang={len(nat_examples)}")
    return std_examples + nat_examples


def compute_span_loss(out: dict[str, torch.Tensor], batch: list[LabeledSentence], word_mask: torch.Tensor) -> torch.Tensor:
    dev = word_mask.device
    B, L = word_mask.shape
    y_rule = torch.tensor([ex.is_rule for ex in batch], device=dev, dtype=torch.float32)
    y_act = torch.tensor([ex.slot_active for ex in batch], device=dev, dtype=torch.float32)       # (B, K)
    y_mode = torch.tensor([ex.slot_subj_mode for ex in batch], device=dev, dtype=torch.long)       # (B, K)
    y_pol = torch.tensor([ex.slot_pol for ex in batch], device=dev, dtype=torch.float32)           # (B, K)

    y_sm = torch.zeros((B, N_SLOTS, L), device=dev, dtype=torch.float32)
    y_pm = torch.zeros((B, N_SLOTS, L), device=dev, dtype=torch.float32)
    for bi, ex in enumerate(batch):
        wl = min(L, len(ex.words))
        for k in range(N_SLOTS):
            y_sm[bi, k, :wl] = torch.tensor(ex.subj_masks[k][:wl], device=dev, dtype=torch.float32)
            y_pm[bi, k, :wl] = torch.tensor(ex.pred_masks[k][:wl], device=dev, dtype=torch.float32)

    loss_rule = F.binary_cross_entropy_with_logits(out["sent_rule_logits"], y_rule)
    loss_act = F.binary_cross_entropy_with_logits(out["slot_active_logits"], y_act)

    act_f = y_act  # (B, K)
    n_act = act_f.sum().clamp_min(1.0)
    loss_mode = (F.cross_entropy(out["slot_subj_mode_logits"].reshape(-1, 3), y_mode.reshape(-1), reduction="none").view(B, N_SLOTS) * act_f).sum() / n_act
    loss_pol = (F.binary_cross_entropy_with_logits(out["slot_pol_logits"], y_pol, reduction="none") * act_f).sum() / n_act

    # Weighted BCE for sparse token masks (pos_weight=4.0 prevents collapse to all-zeros)
    w_valid = word_mask.float().unsqueeze(1)  # (B, 1, L)
    span_sub_active = ((y_mode == SUBJ_SPAN).float() * act_f).unsqueeze(-1) * w_valid
    pos_w = torch.tensor(4.0, device=dev)
    l_sm = (F.binary_cross_entropy_with_logits(out["subj_logits"], y_sm, pos_weight=pos_w, reduction="none") * span_sub_active).sum() / span_sub_active.sum().clamp_min(1.0)

    pred_active = act_f.unsqueeze(-1) * w_valid
    l_pm = (F.binary_cross_entropy_with_logits(out["pred_logits"], y_pm, pos_weight=pos_w, reduction="none") * pred_active).sum() / pred_active.sum().clamp_min(1.0)

    return loss_rule + loss_act + loss_mode + loss_pol + 2.5 * l_sm + 2.5 * l_pm


def train_brick1_model(
    tag: str,
    corpus: list[LabeledSentence],
    *,
    epochs: int = 8,
    batch_size: int = 64,
    lr: float = 5e-4,
    smoke: bool = False,
) -> tuple[ByteSpanVSAEncoder, dict[str, Any]]:
    ckpt_path = RESULTS_DIR / f"phase11_{tag}.pt"
    enc = ByteSpanVSAEncoder(d_model=384, n_heads=6, n_enc_layers=6, n_dec_layers=2, d_ff=1536).to("cuda")
    n_params = sum(p.numel() for p in enc.parameters())
    if not smoke and ckpt_path.exists():
        print(f"=== [BRICK1-{tag}] LOADING CHECKPOINT ({ckpt_path.name}, {n_params/1e6:.2f}M params) ===")
        enc.load_state_dict(torch.load(ckpt_path, map_location="cuda", weights_only=True))
        enc.eval()
        return enc, {"n_params": n_params, "loaded_from_cache": True}

    print(f"\n=== [BRICK1-{tag}] TRAINING FROM SCRATCH ({n_params/1e6:.2f}M params, {len(corpus)} sents, epochs={epochs}, smoke={smoke}) ===")
    opt = torch.optim.AdamW(enc.parameters(), lr=lr, weight_decay=0.01)
    rng = random.Random(2026)
    total_steps = max(1, (len(corpus) // batch_size) * epochs)
    t0 = time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    enc.train()

    step = 0
    losses: list[float] = []
    for ep in range(epochs):
        order = list(range(len(corpus)))
        rng.shuffle(order)
        for st in range(0, len(order), batch_size):
            sub_idx = order[st : st + batch_size]
            if len(sub_idx) < 4:
                continue
            batch = [augment_lexical_ood(corpus[i], rng, p_replace=0.65) for i in sub_idx]
            bids, wmask = encode_word_bytes_batch([ex.words for ex in batch], device="cuda")
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = enc(bids, wmask)
                loss = compute_span_loss(out, batch, wmask)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss at step={step}: {loss.item()}")
            loss.backward()
            grad_norm = float(torch.nn.utils.clip_grad_norm_(enc.parameters(), 1.0).item())
            # Cosine LR
            warmup = max(1, int(0.05 * total_steps))
            if step < warmup:
                cur_lr = lr * float(step + 1) / float(warmup)
            else:
                prog = float(step - warmup) / float(max(1, total_steps - warmup))
                cur_lr = lr * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))
            for pg in opt.param_groups:
                pg["lr"] = cur_lr
            opt.step()
            losses.append(float(loss.item()))
            step += 1
            if smoke and step >= 3:
                vram_mb = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)
                print(f"  [SMOKE step={step}] loss={loss.item():.4f} | grad_norm={grad_norm:.3f} | peak_vram={vram_mb:.0f} MB")
                enc.eval()
                return enc, {"n_params": n_params, "smoke_loss": round(float(loss.item()), 4), "peak_vram_mb": round(vram_mb, 1)}
        avg_l = float(np.mean(losses[-max(1, len(order) // batch_size):]))
        vram_mb = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)
        print(f"  [BRICK1-{tag} ep={ep+1:2d}/{epochs}] loss={avg_l:.4f} | lr={cur_lr:.2e} | peak_vram={vram_mb:.0f} MB | {time.perf_counter()-t0:.1f}s")

    peak_mb = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)
    train_s = time.perf_counter() - t0
    torch.save(enc.state_dict(), ckpt_path)
    enc.eval()
    print(f"  [Saved] {ckpt_path} ({train_s:.1f}s, peak_vram={peak_mb:.0f} MB)")
    return enc, {"n_params": n_params, "final_loss": round(avg_l, 4), "peak_vram_mb": round(peak_mb, 1), "train_seconds": round(train_s, 1)}


def make_random_ood_swap_items(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """
    Anti-memorization stress test: replaces EVERY named entity, animal, and adjective in Standard
    ProofWriter test tasks with completely unseen OOD crypto-tokens (including Cyrillic & hyphenated IDs)!
    """
    rng = random.Random(9999)
    ood_ents = ["Zorv-9X", "Ксенон-77", "Aethel-4", "Vexor-12", "Орион-5", "Talyx-3", "Nemor-8", "Лира-19", "Kestrel-6", "Drakon-2"]
    ood_preds = ["blorfic", "kraxen", "zintal", "morfed", "quvrix", "velkor", "plinthic", "draxel", "sornik", "fralux", "grentic", "tovral", "nexul", "brolin"]
    known_names = ["Anne", "Alan", "Bob", "Charlie", "Dave", "Erin", "Fiona", "Gary", "Harry"]
    known_animals = ["bald eagle", "bear", "cat", "cow", "dog", "lion", "mouse", "rabbit", "squirrel", "tiger"]
    known_adjs = ["big", "blue", "cold", "furry", "green", "kind", "nice", "quiet", "red", "rough", "round", "smart", "white", "young"]

    swapped = []
    for item in items:
        if item["config"] not in {"depth-0", "depth-2", "depth-3", "depth-5"}:
            continue
        ent_shuf = ood_ents[:]; rng.shuffle(ent_shuf)
        prd_shuf = ood_preds[:]; rng.shuffle(prd_shuf)
        nmap = dict(zip(known_names, ent_shuf))
        amap = dict(zip(known_animals, [e.lower() for e in ent_shuf]))
        pmap = dict(zip(known_adjs, prd_shuf))

        def _swap_txt(txt: str) -> str:
            out = txt
            for k, v in amap.items():
                out = re.sub(rf"\b{k}\b", v, out, flags=re.IGNORECASE)
            for k, v in nmap.items():
                out = re.sub(rf"\b{k}\b", v, out)
            for k, v in pmap.items():
                out = re.sub(rf"\b{k}\b", v, out, flags=re.IGNORECASE)
            return out

        new_it = dict(item)
        new_it["theory"] = _swap_txt(item["theory"])
        new_it["question"] = _swap_txt(item["question"])
        swapped.append(new_it)
    return swapped


@torch.no_grad()
def eval_brick1_on_items(
    enc: ByteSpanVSAEncoder,
    items: list[dict[str, Any]],
    *,
    tau: float = -9.00,
) -> tuple[list[str], list[tuple[float, float]], float]:
    byte_jl = IntraWordByteJL(d_out=128, seed=2026)
    fhrr = FHRRAtomProjector(d_emb=128, d_freq=128, seed=7070)
    torch.cuda.synchronize()
    t0 = time.perf_counter()

    preds: list[str] = []
    energies: list[tuple[float, float]] = []
    for item in items:
        t_sents = split_sentences(item["theory"])
        q_sent = item["question"].strip()
        all_s = t_sents + [q_sent]
        slots = extract_vector_slots_from_batch(enc, byte_jl, all_s, device="cuda")
        res = solve_vector_episode_zero_llm(slots[:-1], slots[-1], byte_jl, fhrr, tau=tau)
        preds.append(res["answer"])
        energies.append((res["energy_q"], res["energy_not_q"]))

    torch.cuda.synchronize()
    ms_per_task = (time.perf_counter() - t0) * 1000.0 / max(1, len(items))
    return preds, energies, ms_per_task


def calibrate_tau_val(enc: ByteSpanVSAEncoder, val_items: list[dict[str, Any]], min_unk_recall: float = 0.90) -> tuple[float, float]:
    _, val_e, _ = eval_brick1_on_items(enc, val_items, tau=-9.00)
    cands = np.linspace(-9.95, -7.50, 100)
    unk_e = [e for e, x in zip(val_e, val_items) if x["answer"] == "Unknown"]
    valid = []
    for t in cands:
        tf = float(t)
        def _dec(eq, enq):
            if eq <= tf and eq <= enq: return "True"
            if enq <= tf and enq < eq: return "False"
            return "Unknown"
        u_rec = float(np.mean([_dec(eq, enq) == "Unknown" for eq, enq in unk_e])) if unk_e else 1.0
        if u_rec < min_unk_recall:
            continue
        acc = float(np.mean([_dec(eq, enq) == x["answer"] for (eq, enq), x in zip(val_e, val_items)]))
        valid.append((tf, acc))
    if not valid:
        return -9.20, 0.0
    best_acc = max(v[1] for v in valid)
    plat = [v[0] for v in valid if v[1] >= best_acc - 1e-12]
    return 0.5 * (plat[0] + plat[-1]), round(best_acc * 100.0, 1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="Run fast 3-step smoke test + span labeler audit")
    ap.add_argument("--epochs", type=int, default=8)
    args = ap.parse_args()

    t_all = time.perf_counter()
    data = json.loads(DATA_PATH.read_text(encoding="utf-8"))
    val_items, test_items = data["val"], data["test"]
    val_th = {x["theory"].strip() for x in val_items}
    tst_th = {x["theory"].strip() for x in test_items}

    if args.smoke:
        c_smoke = build_training_corpus(val_th, tst_th, include_natlang=True, max_std_sents=300, max_nat_sents=300)
        print("Sample Standard label:", c_smoke[0].words, "is_rule=", c_smoke[0].is_rule, "act=", c_smoke[0].slot_active)
        nat_s = [x for x in c_smoke if x.source == "natlang"]
        if nat_s:
            print("Sample NatLang label:", nat_s[0].words, "is_rule=", nat_s[0].is_rule, "act=", nat_s[0].slot_active, "pm0=", [w for w, m in zip(nat_s[0].words, nat_s[0].pred_masks[0]) if m])
        _, meta = train_brick1_model("smoke", c_smoke, epochs=1, batch_size=32, smoke=True)
        print("[SMOKE PASS]", meta)
        return

    # 1. Build 0-LLM corpora (strictly 0 overlap with val/test, 0 birds-electricity!)
    corpus_std = build_training_corpus(val_th, tst_th, include_natlang=False, max_std_sents=18000)
    corpus_multi = build_training_corpus(val_th, tst_th, include_natlang=True, max_std_sents=18000, max_nat_sents=18000)

    # 2. Train Model A (Strict Zero-Shot OOD: Standard only) and Model B (MultiStyle: Standard + NatLang, still 0 BirdsElec!)
    enc_zs, meta_zs = train_brick1_model("zeroshot_std", corpus_std, epochs=args.epochs)
    enc_ms, meta_ms = train_brick1_model("multistyle", corpus_multi, epochs=args.epochs)

    # 3. Anti-memorization OOD Swap test set (unseen crypto entities & predicates!)
    ood_swap_items = make_random_ood_swap_items(test_items)
    pw_fs_3b = json.loads((RESULTS_DIR / "phase8a_fewshot_cache_3b.json").read_text(encoding="utf-8"))
    y_true = [x["answer"] for x in test_items]

    print("\n================ PHASE 11: BRICK 1 (0% LLM, 15.5M PARAMS, <5 ms) OOD & PROOFWRITER-510 EXAM ================")
    results: dict[str, Any] = {}
    for tag, lbl, enc, tmeta in (
        ("brick1_zeroshot_std", "Brick1 ZeroShot (Std-only train, 0% LLM)", enc_zs, meta_zs),
        ("brick1_multistyle", "Brick1 MultiStyle (Std+NatLang, 0% LLM)", enc_ms, meta_ms),
    ):
        tau, val_acc = calibrate_tau_val(enc, val_items, min_unk_recall=0.90)
        preds, _, ms_pw = eval_brick1_on_items(enc, test_items, tau=tau)
        row = eval_table_row(lbl, preds, test_items, ms_pw, 0.0)

        # Anti-memorization exam: Random OOD Entity + Predicate Swap!
        ood_preds, _, ms_ood = eval_brick1_on_items(enc, ood_swap_items, tau=tau)
        ood_acc = round(float(np.mean([p == x["answer"] for p, x in zip(ood_preds, ood_swap_items)]) * 100.0), 1)
        std_acc = row["by_domain"]["Standard"]
        print(f"      [OOD STRESS TEST] Random Crypto-Entity/Pred Swap (n={len(ood_swap_items)}): {ood_acc:.1f}% (vs Standard {std_acc:.1f}%, delta={ood_acc - std_acc:+.1f} pp) | tau={tau:.3f} (val={val_acc}%)")

        sig_vs_3b_cot = mcnemar_exact_p(preds, pw_fs_3b["pred_cot_fs"], y_true)
        print(f"      [McNemar vs Qwen2.5-3B 4-shot CoT (51.0%, 200x larger)]: {sig_vs_3b_cot}")
        row.update({
            "n_params": tmeta["n_params"],
            "tau": round(tau, 3),
            "val_acc_pct": val_acc,
            "ood_random_swap_pct": ood_acc,
            "ood_swap_delta_vs_std_pp": round(ood_acc - std_acc, 1),
            "mcnemar_vs_qwen3b_4shot_cot": sig_vs_3b_cot,
            "train_meta": tmeta,
        })
        results[tag] = row

    p_out = RESULTS_DIR / "phase11_brick1_zero_llm_results.json"
    p_out.write_text(json.dumps({"n_val": len(val_items), "n_test": len(test_items), "n_ood_swap": len(ood_swap_items), "results": results, "elapsed_s": round(time.perf_counter() - t_all, 1)}, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[DONE] Saved {p_out} ({time.perf_counter() - t_all:.1f}s)")


if __name__ == "__main__":
    main()
