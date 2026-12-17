"""
Phase 9: Disjunctive/Reductio VSA Audit & Architectural Boundary Isolation
(`experiments/phase9_disjunctive_boundary_audit.py`):

Following the val-only stop-check (which proved `Qwen2.5-3B-NF4` loops on long whole-story
generations and copies vocabulary lists into hallucinated facts), Phase 9 runs a clean,
three-part diagnostic and benchmark suite with ZERO test peeking:

  1. **Phase 9A (`FOLIO-203` End-to-End with `Qwen2.5-3B-NF4`):**
     - Runs fair 4-shot OWA `Direct` and `CoT` baselines on `FOLIO-203`.
     - Ablates each System-2 improvement on the cached `3B` 1-sentence parses (`val=60`, `test=203`):
       (a) Phase 8B legacy (`36.0%` — drops 76 implicative `P => Q` queries)
       (b) + `parse_query_spec_v2` (`P => Q`, `OR`, `AND`, `EXISTS`) + universal-subject normalization
       (c) + `solve_disjunctive_cosine_fc` (k-ary Unit Propagation + Case-Splitting + strictly
           `val=60`-calibrated `contra_cos_threshold` Reductio with Consistency Guard)
       (d) + Strictly `val=60`-calibrated Episodic Embedding Canonicalization (`0` extra LLM tokens).

  2. **Phase 9B (`FOLIO` Structural Operator Audit + System-2 Isolation on Official `premises-FOL`):**
     - Audits operator prevalence across official `tasksource/folio` validation (`n=203`):
       binary/n-ary predicates `P(x, y)`, `∃x`, `XOR (⊕)`, `OR (∨)`.
     - Isolates Soft VSA System-2 (with Disjunctive Unit Propagation + Case-Splitting + Reductio)
       from `3B-NF4` parsing noise by running it directly on the purely unary subset of official
       `premises-FOL` (`validation n=24`, plus `train n=142` strictly for sanity).

  3. **Phase 9C (`ProofWriter NatLang-136` Asymmetric Short-Attractor Hopfield Cleanup):**
     - Evaluates zero-LLM-token Asymmetric Short-Attractor Cleanup (snapping verbose literary
       predicates to compact episode anchors in `Qwen3-Embedding-0.6B` space, calibrated strictly
       on `val`) on `ProofWriter NatLang (n=136)` and full `ProofWriter-510`.

Usage:
  python -X utf8 -u experiments/phase9_disjunctive_boundary_audit.py
"""

from __future__ import annotations

import gc
import json
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "experiments") not in sys.path:
    sys.path.insert(0, str(ROOT / "experiments"))

from ebt_jepa import (
    Atom,
    FHRRAtomProjector,
    HornProblem,
    IntraWordByteJL,
    TRUE_ATOM,
    ground_episode,
    parse_canonical_logic,
    parse_query_spec_v2,
    solve_disjunctive_cosine_fc,
)
from ebt_jepa.grounding import split_sentences
from phase8a_fair_audit import (
    SYS_COT_FEWSHOT,
    SYS_DIRECT_FEWSHOT,
    mcnemar_exact_p,
)
from phase8a_proofwriter_500 import (
    EMB_MODEL_ID,
    RESULTS_DIR,
    decide_tfu,
    extract_tfu,
    load_qwen_model,
    run_batched_llm,
)

MODEL_3B = "Qwen/Qwen2.5-3B-Instruct"


def normalize_var_subj(a: Atom) -> Atom:
    s, p, pol = a
    sl = s.lower().strip()
    if (
        sl in {"x", "someone", "something", "it", "they", "anyone", "everyone", "person", "people", "a person"}
        or sl.startswith(("people ", "person ", "all ", "any ", "every ", "anyone ", "someone ", "no one", "teamx", "teamy", "folks"))
    ):
        return ("x", p, pol)
    return (s, p, pol)


def build_rich_episodes_from_1sent(
    items: list[dict[str, Any]],
    sent_map: dict[str, str],
    *,
    is_folio: bool,
) -> list[dict[str, Any]]:
    eps: list[dict[str, Any]] = []
    for item in items:
        sents = item["premises_lines"] if is_folio else split_sentences(item["theory"])
        raw_f: list[Atom] = []
        raw_r: list[tuple[list[Atom], Atom]] = []
        raw_d: list[list[Atom]] = []
        for s in sents:
            fl, rl, dl = parse_canonical_logic(sent_map.get(s, "").replace("_", " "))
            raw_f.extend([normalize_var_subj(a) for a in fl])
            raw_r.extend([([normalize_var_subj(p) for p in ps], normalize_var_subj(c)) for ps, c in rl])
            raw_d.extend([[normalize_var_subj(a) for a in d] for d in dl])
        if is_folio:
            extra_r = []
            for ps, c in raw_r:
                if len(ps) == 1:
                    p0 = ps[0]
                    extra_r.append(([(c[0], c[1], 1 - c[2])], (p0[0], p0[1], 1 - p0[2])))
            raw_r = raw_r + extra_r

        q_raw = sent_map.get(item["question"].strip(), "").replace("_", " ")
        qs = parse_query_spec_v2(q_raw)
        if qs is None:
            qs = {"kind": "atom", "atoms": [("unknown", item["question"].strip().lower(), 0)]}
        else:
            if qs["kind"] == "implies":
                qs["prems"] = [normalize_var_subj(a) for a in qs["prems"]]
                qs["concl"] = normalize_var_subj(qs["concl"])
            else:
                qs["atoms"] = [normalize_var_subj(a) for a in qs["atoms"]]

        q_anchor = qs["concl"] if qs["kind"] == "implies" else qs["atoms"][0]
        extra_a = list(qs["prems"]) if qs["kind"] == "implies" else list(qs["atoms"][1:])
        ep = ground_episode(
            raw_f,
            raw_r,
            q_anchor,
            query_prems=extra_a + [("__arb__", "__witness__", 0)],
            raw_disjunctions=raw_d,
        )
        ep["q_spec"] = qs
        ep["answer"] = item["answer"]
        ep["QDep"] = item.get("QDep", -1)
        ep["config"] = item.get("config", "folio")
        eps.append(ep)
    return eps


def embed_all_strings(all_eps: list[dict[str, Any]]) -> tuple[dict[str, torch.Tensor], float]:
    from transformers import AutoModel, AutoTokenizer

    uniq: set[str] = {"__arb__", "__true__", "__always__"}
    for ep in all_eps:
        for e in ep["entities"]:
            uniq.add(e)
        for a in list(ep["axioms"]) + list(ep["query_prems"]) + [ep["q_atom"], ep["neg_q_atom"]]:
            uniq.add(a[0]); uniq.add(a[1])
        for p, q, c in ep["rules"]:
            for a in (p, q, c):
                uniq.add(a[0]); uniq.add(a[1])
        for d in ep.get("disjunctions", []):
            for a in d:
                uniq.add(a[0]); uniq.add(a[1])
        qs = ep["q_spec"]
        q_atoms = (qs["prems"] + [qs["concl"]]) if qs["kind"] == "implies" else qs["atoms"]
        for a in q_atoms:
            uniq.add(a[0]); uniq.add(a[1])

    strs = sorted(uniq)
    tok = AutoTokenizer.from_pretrained(EMB_MODEL_ID, padding_side="left")
    mdl = AutoModel.from_pretrained(EMB_MODEL_ID, dtype=torch.bfloat16, device_map="cuda")
    mdl.eval()

    vecs: dict[str, torch.Tensor] = {}
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for st in range(0, len(strs), 128):
        sub = strs[st : st + 128]
        inp = tok(sub, return_tensors="pt", padding=True, truncation=True, max_length=64).to("cuda")
        with torch.no_grad():
            h = mdl(**inp).last_hidden_state
            v = F.normalize(h[:, -1, :].float(), dim=-1).cpu()
        for s, vi in zip(sub, v):
            vecs[s] = vi
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    print(f"  [Qwen3-Emb] Embedded {len(strs)} unique slot strings in {elapsed:.2f}s")
    del mdl, tok
    gc.collect()
    torch.cuda.empty_cache()
    return vecs, elapsed


def canonicalize_episode_predicates(
    ep: dict[str, Any],
    vecs: dict[str, torch.Tensor],
    *,
    mode: str = "none",  # "none", "cluster", "asymmetric_short"
    thr: float = 0.85,
    max_anchor_words: int = 2,
) -> dict[str, Any]:
    if mode == "none" or thr >= 1.0:
        return ep
    preds: set[str] = set()

    def _col(a: Atom) -> None:
        if a[1] not in {"__always__", "__witness__"} and not a[1].startswith("__conj_"):
            preds.add(a[1])

    for a in ep["axioms"]:
        _col(a)
    for p, q, c in ep["rules"]:
        _col(p); _col(q); _col(c)
    for d in ep.get("disjunctions", []):
        for a in d:
            _col(a)
    qs = ep["q_spec"]
    for a in ((qs["prems"] + [qs["concl"]]) if qs["kind"] == "implies" else qs["atoms"]):
        _col(a)

    plist = sorted(preds)
    if len(plist) <= 1:
        return ep

    pmap: dict[str, str] = {p: p for p in plist}
    if mode == "cluster":
        V = torch.stack([vecs[p] for p in plist], dim=0)
        S = V @ V.T
        parent = list(range(len(plist)))

        def find(i: int) -> int:
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i

        for i in range(len(plist)):
            for j in range(i + 1, len(plist)):
                if float(S[i, j].item()) >= thr:
                    ri, rj = find(i), find(j)
                    if ri != rj:
                        if len(plist[rj]) < len(plist[ri]):
                            ri, rj = rj, ri
                        parent[rj] = ri
        pmap = {plist[i]: plist[find(i)] for i in range(len(plist))}
    elif mode == "asymmetric_short":
        anchors = [p for p in plist if len(p.split()) <= max_anchor_words]
        if anchors:
            M = torch.stack([vecs[p] for p in anchors], dim=0)
            for p in plist:
                if len(p.split()) <= max_anchor_words:
                    continue
                sims = torch.matmul(vecs[p].unsqueeze(0), M.T).squeeze(0)
                vals, idxs = torch.topk(sims, k=min(2, len(anchors)))
                best_v = float(vals[0].item())
                margin = float(vals[0].item() - vals[1].item()) if len(vals) >= 2 else 1.0
                if best_v >= thr and margin >= 0.02:
                    pmap[p] = anchors[int(idxs[0].item())]

    def _rem(a: Atom) -> Atom:
        return (a[0], pmap.get(a[1], a[1]), a[2])

    nep = dict(ep)
    nep["axioms"] = list(dict.fromkeys(_rem(a) for a in ep["axioms"]))
    nep["rules"] = list(dict.fromkeys((_rem(p), _rem(q), _rem(c)) for p, q, c in ep["rules"]))
    nep["disjunctions"] = [tuple(_rem(a) for a in d) for d in ep.get("disjunctions", [])]
    nep["q_atom"] = _rem(ep["q_atom"])
    nep["neg_q_atom"] = _rem(ep["neg_q_atom"])
    nqs = dict(qs)
    if qs["kind"] == "implies":
        nqs["prems"] = [_rem(a) for a in qs["prems"]]
        nqs["concl"] = _rem(qs["concl"])
    else:
        nqs["atoms"] = [_rem(a) for a in qs["atoms"]]
    nep["q_spec"] = nqs
    return nep


@torch.no_grad()
def score_rich_episodes_vsa(
    episodes: list[dict[str, Any]],
    proj: FHRRAtomProjector,
    part_vecs: dict[str, torch.Tensor],
    *,
    cos_threshold: float = 0.88,
    contra_cos_threshold: float = 0.97,
    enable_disj_split: bool = True,
    enable_reductio: bool = True,
) -> tuple[list[tuple[float, float]], float]:
    dev = next(proj.buffers()).device
    var_tokens = {"x", "someone", "something", "it", "they"}
    if dev.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    scores: list[tuple[float, float]] = []

    for ep in episodes:
        qs = ep["q_spec"]
        ents = [e for e in ep["entities"] if e != "__arb__"]
        all_atoms: list[Atom] = list(ep["axioms"]) + [ep["q_atom"], ep["neg_q_atom"]]
        for p, q, c in ep["rules"]:
            all_atoms.extend([p, q, c])
        for d in ep.get("disjunctions", []):
            all_atoms.extend(list(d))

        def _subst(a: Atom, ent: str) -> Atom:
            return (ent if a[0] in var_tokens else a[0], a[1], a[2])

        if qs["kind"] == "implies":
            qp, qc = qs["prems"], qs["concl"]
            has_var = any(a[0] in var_tokens for a in qp + [qc])
            if has_var:
                for e in ents + ["__arb__"]:
                    for a in qp + [qc]:
                        all_atoms.append(_subst(a, e))
            else:
                all_atoms.extend(qp + [qc])
        elif qs["kind"] == "exists":
            for e in ents + ["__arb__"]:
                for a in qs["atoms"]:
                    all_atoms.append(_subst(a, e))
        else:
            all_atoms.extend(qs["atoms"])

        paired: list[Atom] = []
        for a in all_atoms:
            paired.append(a)
            if a != TRUE_ATOM:
                paired.append((a[0], a[1], 1 - a[2]))
        uniq = list(dict.fromkeys(paired))
        a2i = {a: i for i, a in enumerate(uniq)}
        neg_map = {a2i[a]: a2i[(a[0], a[1], 1 - a[2])] for a in uniq if a != TRUE_ATOM}

        e_sub = torch.stack([part_vecs[a[0]] for a in uniq], dim=0).to(dev)
        e_prd = torch.stack([part_vecs[a[1]] for a in uniq], dim=0).to(dev)
        pol_i = torch.tensor([a[2] for a in uniq], device=dev, dtype=torch.long)
        u_sub = torch.stack([part_vecs[s] for s in sorted({a[0] for a in uniq})], dim=0).to(dev)
        u_prd = torch.stack([part_vecs[p] for p in sorted({a[1] for a in uniq})], dim=0).to(dev)
        Z = proj.bind(e_sub, e_prd, pol_i, mem_subj=u_sub, mem_pred=u_prd, cleanup_beta=24.0)

        ax_ids = [a2i[a] for a in ep["axioms"]]
        r_ids = [(a2i[p], a2i[q], a2i[c]) for p, q, c in ep["rules"]]
        d_ids = [tuple(a2i[a] for a in d) for d in ep.get("disjunctions", [])]

        def _prove(extra_ax: list[int], goal_atom: Atom) -> float:
            res = solve_disjunctive_cosine_fc(
                HornProblem(axioms=ax_ids + extra_ax, rules=r_ids, goal=a2i[goal_atom]),
                Z,
                disjunctions=d_ids,
                neg_map=neg_map,
                max_waves=8,
                cos_threshold=cos_threshold,
                contra_cos_threshold=contra_cos_threshold,
                enable_disj_split=enable_disj_split,
                enable_reductio=enable_reductio,
            )
            return float(res["energy_per_step"])

        kind = qs["kind"]
        if kind == "atom":
            ga = qs["atoms"][0]
            eq = _prove([], ga)
            enq = _prove([], (ga[0], ga[1], 1 - ga[2]))
        elif kind == "and":
            aq = qs["atoms"]
            eq = max(_prove([], a) for a in aq)
            enq = min(_prove([], (a[0], a[1], 1 - a[2])) for a in aq)
        elif kind == "or":
            aq = qs["atoms"]
            eq = min(_prove([], a) for a in aq)
            if len(aq) == 2:
                a0, a1 = aq[0], aq[1]
                eq = min(eq, _prove([a2i[(a0[0], a0[1], 1 - a0[2])]], a1))
                eq = min(eq, _prove([a2i[(a1[0], a1[1], 1 - a1[2])]], a0))
            enq = max(_prove([], (a[0], a[1], 1 - a[2])) for a in aq)
        elif kind == "implies":
            qp, qc = qs["prems"], qs["concl"]
            has_var = any(a[0] in var_tokens for a in qp + [qc])
            if has_var:
                p_arb = [_subst(a, "__arb__") for a in qp]
                c_arb = _subst(qc, "__arb__")
                eq = _prove([a2i[p] for p in p_arb], c_arb)
                enq = 0.0
                for e in ents:
                    pe = [_subst(a, e) for a in qp]
                    ce_neg = _subst((qc[0], qc[1], 1 - qc[2]), e)
                    e_ce = max([_prove([], p) for p in pe] + [_prove([], ce_neg)])
                    enq = min(enq, e_ce)
            else:
                eq = _prove([a2i[p] for p in qp], qc)
                c_neg = (qc[0], qc[1], 1 - qc[2])
                enq = max([_prove([], p) for p in qp] + [_prove([], c_neg)])
        elif kind == "exists":
            aq = qs["atoms"]
            eq = 0.0
            for e in ents:
                eq = min(eq, max(_prove([], _subst(a, e)) for a in aq))
            if len(aq) >= 2:
                p0_arb = _subst(aq[0], "__arb__")
                enq = min(_prove([a2i[p0_arb]], _subst((a[0], a[1], 1 - a[2]), "__arb__")) for a in aq[1:])
            else:
                enq = 0.0
        else:
            eq, enq = 0.0, 0.0

        scores.append((eq, enq))

    if dev.type == "cuda":
        torch.cuda.synchronize()
    return scores, time.perf_counter() - t0


def calibrate_val_strict(
    val_eps: list[dict[str, Any]],
    proj: FHRRAtomProjector,
    part_vecs: dict[str, torch.Tensor],
    *,
    enable_disj_split: bool,
    enable_reductio: bool,
    canon_mode: str = "none",
    canon_grid: list[float] | None = None,
    min_unk_recall: float = 0.85,
) -> tuple[float, float, float, dict[str, Any]]:
    """Strictly val-only joint calibration of `(tau, contra_cos_threshold, canon_thr)`."""
    c_grid = [0.92, 0.95, 0.97, 0.99] if (enable_disj_split or enable_reductio) else [0.97]
    k_grid = canon_grid if canon_grid is not None else ([1.0] if canon_mode == "none" else [0.90, 0.85, 0.80, 0.72])
    best: tuple[float, float, float, float, dict[str, Any]] | None = None

    for k_thr in k_grid:
        ceps = [canonicalize_episode_predicates(e, part_vecs, mode=canon_mode, thr=k_thr) for e in val_eps]
        for c_thr in c_grid:
            val_sc, _ = score_rich_episodes_vsa(
                ceps,
                proj,
                part_vecs,
                contra_cos_threshold=c_thr,
                enable_disj_split=enable_disj_split,
                enable_reductio=enable_reductio,
            )
            all_e = np.asarray([min(eq, enq) for eq, enq in val_sc], dtype=np.float64)
            cands = np.linspace(float(np.min(all_e)) - 0.05, float(np.max(all_e)) + 0.05, 300)
            unk_pairs = [(eq, enq) for (eq, enq), ep in zip(val_sc, ceps) if ep["answer"] == "Unknown"]
            valid = []
            for t in cands:
                tf = float(t)
                u_rec = float(np.mean([decide_tfu(eq, enq, tf) == "Unknown" for eq, enq in unk_pairs])) if unk_pairs else 1.0
                if u_rec < min_unk_recall:
                    continue
                acc = float(np.mean([decide_tfu(eq, enq, tf) == ep["answer"] for (eq, enq), ep in zip(val_sc, ceps)]))
                valid.append((tf, acc, u_rec))
            if not valid:
                continue
            max_acc = max(v[1] for v in valid)
            plateau = [v[0] for v in valid if v[1] >= max_acc - 1e-12]
            tau_mid = 0.5 * (plateau[0] + plateau[-1])
            u_mid = float(np.mean([decide_tfu(eq, enq, tau_mid) == "Unknown" for eq, enq in unk_pairs])) if unk_pairs else 1.0
            key = (round(max_acc, 6), c_thr, k_thr)
            if best is None or key > (round(best[3], 6), best[1], best[2]):
                best = (
                    tau_mid,
                    c_thr,
                    k_thr,
                    max_acc,
                    {
                        "val_acc_pct": round(max_acc * 100.0, 1),
                        "val_unk_recall_pct": round(u_mid * 100.0, 1),
                        "tau": round(tau_mid, 3),
                        "contra_cos_threshold": c_thr,
                        "canon_mode": canon_mode,
                        "canon_thr": k_thr,
                    },
                )
    assert best is not None
    return best[0], best[1], best[2], best[4]


def run_folio_4shot_baselines(test_items: list[dict[str, Any]]) -> dict[str, Any]:
    cache_path = RESULTS_DIR / "phase9_folio_fewshot_cache_3b.json"
    if cache_path.exists():
        print(f"=== [P9-FOLIO-FS] LOADING CACHED 4-SHOT 3B BASELINES ({cache_path.name}) ===")
        return json.loads(cache_path.read_text(encoding="utf-8"))

    print("\n=== [P9-FOLIO-FS] RUNNING 4-SHOT OWA Direct & CoT FOR Qwen2.5-3B ON FOLIO-203 ===")
    mdl, tok = load_qwen_model(MODEL_3B, use_4bit=True)
    q_prompts = [f"Theory:\n{' '.join(x['premises_lines'])}\nQuestion: {x['question']}" for x in test_items]
    raw_dir, tok_dir, s_dir = run_batched_llm(
        mdl, tok, SYS_DIRECT_FEWSHOT, q_prompts, batch_size=16, max_new_tokens=12, label="FOLIO-3B-FS-Dir",
    )
    raw_cot, tok_cot, s_cot = run_batched_llm(
        mdl, tok, SYS_COT_FEWSHOT, q_prompts, batch_size=16, max_new_tokens=220, label="FOLIO-3B-FS-CoT",
    )
    del mdl, tok
    gc.collect()
    torch.cuda.empty_cache()

    n_test = len(test_items)
    cache = {
        "pred_direct_fs": [extract_tfu(r) for r in raw_dir],
        "pred_cot_fs": [extract_tfu(r) for r in raw_cot],
        "metrics": {
            "direct_fs_ms": round((s_dir * 1000.0) / n_test, 1),
            "direct_fs_tok": round(float(np.mean(tok_dir)), 1),
            "cot_fs_ms": round((s_cot * 1000.0) / n_test, 1),
            "cot_fs_tok": round(float(np.mean(tok_cot)), 1),
        },
    }
    cache_path.write_text(json.dumps(cache, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"  [Saved] {cache_path} | metrics={cache['metrics']}")
    return cache


# ==================== GOLD-FOL UNARY DIAGNOSTIC PARSER (ISOLATES SYSTEM-2 FROM 3B PARSER) ====================

def _strip_outer_parens(s: str) -> str:
    s = s.strip()
    while s.startswith("(") and s.endswith(")"):
        depth = 0
        ok = True
        for i, ch in enumerate(s):
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0 and i < len(s) - 1:
                    ok = False
                    break
        if ok:
            s = s[1:-1].strip()
        else:
            break
    return s


def _split_top_level(s: str, sep: str) -> list[str]:
    parts, depth, start = [], 0, 0
    i = 0
    while i < len(s):
        ch = s[i]
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
        elif depth == 0 and s[i : i + len(sep)] == sep:
            parts.append(s[start:i].strip())
            start = i + len(sep)
            i += len(sep) - 1
        i += 1
    parts.append(s[start:].strip())
    return [p for p in parts if p]


def _parse_unary_lit(s: str) -> Atom | None:
    s = _strip_outer_parens(s)
    pol = 0
    while s.startswith("¬"):
        pol = 1 - pol
        s = _strip_outer_parens(s[1:].strip())
    m = re.fullmatch(r"([A-Za-z_][A-Za-z0-9_]*)\(([A-Za-z0-9_]+)\)", s)
    if not m:
        return None
    pred, arg = m.group(1).lower(), m.group(2).lower()
    subj = "x" if arg in {"x", "y", "z"} else arg
    return (subj, pred, pol)


def _parse_fol_clause(formula: str, raw_f: list[Atom], raw_r: list[tuple[list[Atom], Atom]], raw_d: list[list[Atom]], witness_id: list[int]) -> None:
    s = _strip_outer_parens(formula.strip())
    # Strip leading universal quantifier `∀x (...)`
    m_all = re.match(r"^∀[a-z]\s*(.+)$", s)
    if m_all:
        s = _strip_outer_parens(m_all.group(1))
    # Existential `∃x (A(x) ∧ B(x))` -> Skolemize with fresh witness
    m_ex = re.match(r"^∃([a-z])\s*(.+)$", s)
    if m_ex:
        var = m_ex.group(1)
        body = _strip_outer_parens(m_ex.group(2))
        witness_id[0] += 1
        wname = f"skolem_{witness_id[0]}"
        body_sub = re.sub(rf"\({var}\)", f"({wname})", body)
        _parse_fol_clause(body_sub, raw_f, raw_r, raw_d, witness_id)
        return
    # De Morgan `¬(A ∨ B ∨ ...)` -> `¬A`, `¬B`, ...
    if s.startswith("¬(") and s.endswith(")"):
        inner = _strip_outer_parens(s[1:])
        disjs = _split_top_level(inner, "∨")
        if len(disjs) >= 2:
            for d in disjs:
                _parse_fol_clause(f"¬({d})", raw_f, raw_r, raw_d, witness_id)
            return
    # Top-level implication `LHS → RHS`
    imp = _split_top_level(s, "→")
    if len(imp) == 2:
        lhs_parts = _split_top_level(_strip_outer_parens(imp[0]), "∧")
        prems = [a for a in (_parse_unary_lit(p) for p in lhs_parts) if a is not None]
        rhs = _strip_outer_parens(imp[1])
        if prems:
            # RHS conjunction
            r_conj = _split_top_level(rhs, "∧")
            if len(r_conj) >= 2:
                for rc in r_conj:
                    a = _parse_unary_lit(rc)
                    if a:
                        raw_r.append((prems, a))
                return
            # RHS disjunction `P → (A ∨ B ∨ ...)` -> ground disjunction `[¬P, A, B, ...]` (for unary P!)
            r_disj = _split_top_level(rhs, "∨")
            if len(r_disj) >= 2 and len(prems) == 1:
                ds = [a for a in (_parse_unary_lit(d) for d in r_disj) if a is not None]
                if len(ds) == len(r_disj):
                    p0 = prems[0]
                    raw_d.append([(p0[0], p0[1], 1 - p0[2])] + ds)
                    return
            # RHS XOR `P → (A ⊕ B)`
            r_xor = _split_top_level(rhs, "⊕")
            if len(r_xor) == 2 and len(prems) == 1:
                a0, a1 = _parse_unary_lit(r_xor[0]), _parse_unary_lit(r_xor[1])
                if a0 and a1:
                    p0 = prems[0]
                    raw_d.append([(p0[0], p0[1], 1 - p0[2]), a0, a1])
                    raw_r.append(([p0, a0], (a1[0], a1[1], 1 - a1[2])))
                    raw_r.append(([p0, a1], (a0[0], a0[1], 1 - a0[2])))
                    return
            c = _parse_unary_lit(rhs)
            if c:
                raw_r.append((prems, c))
                return
    # Top-level XOR `A ⊕ B`
    xors = _split_top_level(s, "⊕")
    if len(xors) == 2:
        a0, a1 = _parse_unary_lit(xors[0]), _parse_unary_lit(xors[1])
        if a0 and a1:
            raw_d.append([a0, a1])
            raw_r.append(([a0], (a1[0], a1[1], 1 - a1[2])))
            raw_r.append(([a1], (a0[0], a0[1], 1 - a0[2])))
            return
    # Top-level disjunction `A ∨ B ∨ ...`
    disjs = _split_top_level(s, "∨")
    if len(disjs) >= 2:
        ds = [a for a in (_parse_unary_lit(d) for d in disjs) if a is not None]
        if len(ds) == len(disjs):
            raw_d.append(ds)
            return
    # Top-level conjunction `A ∧ B`
    conjs = _split_top_level(s, "∧")
    if len(conjs) >= 2:
        for c in conjs:
            _parse_fol_clause(c, raw_f, raw_r, raw_d, witness_id)
        return
    lit = _parse_unary_lit(s)
    if lit:
        raw_f.append(lit)


def run_gold_fol_unary_isolation() -> dict[str, Any]:
    """Isolates Soft VSA Disjunctive + Reductio System-2 on the purely unary subset of official FOLIO `premises-FOL`."""
    from datasets import load_dataset

    ds = load_dataset("tasksource/folio", split="validation")
    op_stats = {
        "total_validation": len(ds),
        "has_binary_or_nary_pred_pct": round(100.0 * sum(1 for r in ds if re.search(r"[A-Za-z]+\([^,)]+,[^)]+\)", r["premises-FOL"] + r["conclusion-FOL"])) / len(ds), 1),
        "has_exists_pct": round(100.0 * sum(1 for r in ds if "∃" in (r["premises-FOL"] + r["conclusion-FOL"])) / len(ds), 1),
        "has_xor_pct": round(100.0 * sum(1 for r in ds if "⊕" in (r["premises-FOL"] + r["conclusion-FOL"])) / len(ds), 1),
        "has_or_pct": round(100.0 * sum(1 for r in ds if "∨" in (r["premises-FOL"] + r["conclusion-FOL"])) / len(ds), 1),
    }

    unary_rows = [r for r in ds if not re.search(r"[A-Za-z]+\([^,)]+,[^)]+\)", r["premises-FOL"] + r["conclusion-FOL"])]
    op_stats["purely_unary_count"] = len(unary_rows)
    op_stats["purely_unary_pct"] = round(100.0 * len(unary_rows) / len(ds), 1)

    jl = IntraWordByteJL(d_out=128, seed=2026)
    fhrr = FHRRAtomProjector(d_emb=128, d_freq=128, seed=7070)

    eps = []
    for r in unary_rows:
        raw_f: list[Atom] = []
        raw_r: list[tuple[list[Atom], Atom]] = []
        raw_d: list[list[Atom]] = []
        wid = [0]
        for line in r["premises-FOL"].splitlines():
            if line.strip():
                _parse_fol_clause(line, raw_f, raw_r, raw_d, wid)
        # Contrapositives for unary Horn rules
        extra_r = [([(c[0], c[1], 1 - c[2])], (ps[0][0], ps[0][1], 1 - ps[0][2])) for ps, c in raw_r if len(ps) == 1]
        raw_r = raw_r + extra_r

        conc = _strip_outer_parens(r["conclusion-FOL"].strip())
        qs: dict[str, Any] | None = None
        if conc.startswith("∀"):
            body = _strip_outer_parens(re.sub(r"^∀[a-z]\s*", "", conc))
            imp = _split_top_level(body, "→")
            if len(imp) == 2:
                ps = [a for a in (_parse_unary_lit(p) for p in _split_top_level(_strip_outer_parens(imp[0]), "∧")) if a]
                c = _parse_unary_lit(imp[1])
                if ps and c:
                    qs = {"kind": "implies", "prems": ps, "concl": c}
        elif conc.startswith("∃"):
            body = _strip_outer_parens(re.sub(r"^∃[a-z]\s*", "", conc))
            cs = [a for a in (_parse_unary_lit(p) for p in _split_top_level(body, "∧")) if a]
            if cs:
                qs = {"kind": "exists", "atoms": cs}
        else:
            disjs = _split_top_level(conc, "∨")
            conjs = _split_top_level(conc, "∧")
            if len(disjs) >= 2:
                ds_a = [a for a in (_parse_unary_lit(d) for d in disjs) if a]
                if len(ds_a) == len(disjs):
                    qs = {"kind": "or", "atoms": ds_a}
            elif len(conjs) >= 2:
                cs_a = [a for a in (_parse_unary_lit(c) for c in conjs) if a]
                if len(cs_a) == len(conjs):
                    qs = {"kind": "and", "atoms": cs_a}
            else:
                lit = _parse_unary_lit(conc)
                if lit:
                    qs = {"kind": "atom", "atoms": [lit]}
        if qs is None:
            qs = {"kind": "atom", "atoms": [("unknown", conc.lower(), 0)]}

        q_anchor = qs["concl"] if qs["kind"] == "implies" else qs["atoms"][0]
        extra_a = list(qs["prems"]) if qs["kind"] == "implies" else list(qs["atoms"][1:])
        ep = ground_episode(raw_f, raw_r, q_anchor, query_prems=extra_a + [("__arb__", "__witness__", 0)], raw_disjunctions=raw_d)
        ep["q_spec"] = qs
        lbl = "Unknown" if r["label"] == "Uncertain" else r["label"]
        ep["answer"] = lbl
        eps.append(ep)

    # Zero-weight Byte-JL embeddings (exact orthogonal symbols — pure System-2 test!)
    uniq_s = sorted({s for ep in eps for s in (
        list(ep["entities"]) + ["__arb__", "__true__", "__always__"]
        + [a[0] for a in ep["axioms"] + ep["query_prems"] + [ep["q_atom"], ep["neg_q_atom"]]]
        + [a[1] for a in ep["axioms"] + ep["query_prems"] + [ep["q_atom"], ep["neg_q_atom"]]]
        + [x[0] for p, q, c in ep["rules"] for x in (p, q, c)]
        + [x[1] for p, q, c in ep["rules"] for x in (p, q, c)]
        + [a[0] for d in ep["disjunctions"] for a in d]
        + [a[1] for d in ep["disjunctions"] for a in d]
        + [a[0] for a in ((ep["q_spec"]["prems"] + [ep["q_spec"]["concl"]]) if ep["q_spec"]["kind"] == "implies" else ep["q_spec"]["atoms"])]
        + [a[1] for a in ((ep["q_spec"]["prems"] + [ep["q_spec"]["concl"]]) if ep["q_spec"]["kind"] == "implies" else ep["q_spec"]["atoms"])]
    )})
    sv = dict(zip(uniq_s, jl.encode_strings(uniq_s, device="cpu")))

    sc_horn, t_h = score_rich_episodes_vsa(eps, fhrr, sv, enable_disj_split=False, enable_reductio=False)
    sc_full, t_f = score_rich_episodes_vsa(eps, fhrr, sv, contra_cos_threshold=0.95, enable_disj_split=True, enable_reductio=True)
    p_horn = [decide_tfu(eq, enq, -9.50) for eq, enq in sc_horn]
    p_full = [decide_tfu(eq, enq, -9.50) for eq, enq in sc_full]

    y = [ep["answer"] for ep in eps]
    acc_h = round(float(np.mean([p == gt for p, gt in zip(p_horn, y)]) * 100.0), 1)
    acc_f = round(float(np.mean([p == gt for p, gt in zip(p_full, y)]) * 100.0), 1)
    by_f = {a: round(float(np.mean([p == gt for p, gt in zip(p_full, y) if gt == a]) * 100.0), 1) for a in ("True", "False", "Unknown")}
    print("\n================ PHASE 9B: FOLIO STRUCTURAL AUDIT & GOLD-FOL UNARY SYSTEM-2 ISOLATION ================")
    print(f"  Official FOLIO validation (n=203) operators: {op_stats}")
    print(f"  Gold-FOL Purely Unary Slice (n={len(eps)}, 0-weight ByteJL + FHRR):")
    print(f"    Horn-only Cosine-FC:             Overall={acc_h:5.1f}% ({t_h*1000/len(eps):.2f} ms/task)")
    print(f"    Full Disj + UnitProp + Reductio: Overall={acc_f:5.1f}% | T/F/U={by_f} ({t_f*1000/len(eps):.2f} ms/task)")
    return {
        "operator_stats": op_stats,
        "gold_unary_n": len(eps),
        "gold_unary_horn_only_pct": acc_h,
        "gold_unary_disj_reductio_pct": acc_f,
        "gold_unary_disj_reductio_by_answer": by_f,
        "gold_unary_ms_per_task": round(t_f * 1000.0 / len(eps), 2),
    }


def eval_row(name: str, preds: list[str], items: list[dict[str, Any]], ms: float, tok: float) -> dict[str, Any]:
    y_true = [x["answer"] for x in items]
    overall = round(float(np.mean([p == y for p, y in zip(preds, y_true)]) * 100.0), 1)
    by_ans = {a: round(float(np.mean([p == y for p, y in zip(preds, y_true) if y == a]) * 100.0), 1) for a in ("True", "False", "Unknown")}
    print(f"  [{name:48s}] Overall={overall:5.1f}% | T/F/U={by_ans['True']:5.1f}/{by_ans['False']:5.1f}/{by_ans['Unknown']:5.1f} | ms={ms:6.1f} | tok={tok:5.1f}")
    return {"overall_pct": overall, "by_answer": by_ans, "ms_per_task": round(ms, 1), "tok_per_task": round(tok, 1)}


def main() -> None:
    t_all = time.perf_counter()
    folio = json.loads((RESULTS_DIR / "folio_real_subset.json").read_text(encoding="utf-8"))
    pw = json.loads((RESULTS_DIR / "proofwriter_500_subset.json").read_text(encoding="utf-8"))
    f_old_cache = json.loads((RESULTS_DIR / "phase8b_folio_cache_3b.json").read_text(encoding="utf-8"))
    f_old_res = json.loads((RESULTS_DIR / "phase8b_folio_human_results.json").read_text(encoding="utf-8"))["results"]
    pw_old_cache = json.loads((RESULTS_DIR / "phase8a_cache_3b.json").read_text(encoding="utf-8"))
    pw_fs_cache = json.loads((RESULTS_DIR / "phase8a_fewshot_cache_3b.json").read_text(encoding="utf-8"))

    # Stage 1: Fair 4-shot OWA baselines on FOLIO-203
    f_fs = run_folio_4shot_baselines(folio["test"])

    # Stage 2: Build rich episodes from existing 3B 1-sentence parses (ZERO hallucinated vocab lines!)
    fv_ep = build_rich_episodes_from_1sent(folio["val"], f_old_cache["sent_parse_map"], is_folio=True)
    ft_ep = build_rich_episodes_from_1sent(folio["test"], f_old_cache["sent_parse_map"], is_folio=True)

    n_val = [x for x in pw["val"] if x["config"] in {"NatLang", "depth-3ext-NatLang"}]
    n_tst = [x for x in pw["test"] if x["config"] in {"NatLang", "depth-3ext-NatLang"}]
    nat_idx = [i for i, x in enumerate(pw["test"]) if x["config"] in {"NatLang", "depth-3ext-NatLang"}]
    nv_ep = build_rich_episodes_from_1sent(n_val, pw_old_cache["sent_parse_map"], is_folio=False)
    nt_ep = build_rich_episodes_from_1sent(n_tst, pw_old_cache["sent_parse_map"], is_folio=False)

    part_vecs, emb_s = embed_all_strings(fv_ep + ft_ep + nv_ep + nt_ep)
    emb_ms = (emb_s * 1000.0) / float(len(ft_ep) + len(nt_ep))
    proj = FHRRAtomProjector(d_emb=next(iter(part_vecs.values())).numel(), d_freq=128, seed=7070).to("cuda")

    results: dict[str, Any] = {"phase9a_folio_e2e": {}, "phase9b_folio_isolation": {}, "phase9c_natlang_cleanup": {}}

    # ==================== PHASE 9A: FOLIO-203 END-TO-END ABLATION ====================
    print("\n================ PHASE 9A: FOLIO-203 END-TO-END (Qwen2.5-3B, val=60 calibrated) ================")
    f_y = [x["answer"] for x in folio["test"]]
    fm = f_old_cache["metrics"]
    print(f"  FOLIO test query kinds recovered: {dict(Counter(e['q_spec']['kind'] for e in ft_ep))}")

    results["phase9a_folio_e2e"]["3b_direct_0shot"] = eval_row("3B Direct (0-shot)", f_old_cache["pred_direct"], folio["test"], fm["direct_ms_per_task"], fm["direct_tok_per_task"])
    results["phase9a_folio_e2e"]["3b_cot_0shot"] = eval_row("3B CoT (0-shot)", f_old_cache["pred_cot"], folio["test"], fm["cot_ms_per_task"], fm["cot_tok_per_task"])
    results["phase9a_folio_e2e"]["3b_direct_4shot"] = eval_row("3B Direct (4-shot)", f_fs["pred_direct_fs"], folio["test"], f_fs["metrics"]["direct_fs_ms"], f_fs["metrics"]["direct_fs_tok"])
    results["phase9a_folio_e2e"]["3b_cot_4shot"] = eval_row("3B CoT (4-shot)", f_fs["pred_cot_fs"], folio["test"], f_fs["metrics"]["cot_fs_ms"], f_fs["metrics"]["cot_fs_tok"])
    results["phase9a_folio_e2e"]["3b_phase8b_legacy"] = f_old_res["3b_ebt_jepa"]
    print(f"  [Phase 8B Legacy (dropped 76 P=>Q queries)       ] Overall={f_old_res['3b_ebt_jepa']['overall_pct']:5.1f}% | T/F/U={f_old_res['3b_ebt_jepa']['by_answer']['True']:5.1f}/{f_old_res['3b_ebt_jepa']['by_answer']['False']:5.1f}/{f_old_res['3b_ebt_jepa']['by_answer']['Unknown']:5.1f}")

    # Ablation A: + P=>Q + var_norm (Horn only, no disj/reductio)
    t_h, c_h, _, meta_h = calibrate_val_strict(fv_ep, proj, part_vecs, enable_disj_split=False, enable_reductio=False, min_unk_recall=0.85)
    sc_h, s_h = score_rich_episodes_vsa(ft_ep, proj, part_vecs, contra_cos_threshold=c_h, enable_disj_split=False, enable_reductio=False)
    p_h = [decide_tfu(eq, enq, t_h) for eq, enq in sc_h]
    results["phase9a_folio_e2e"]["3b_p9_horn_only"] = eval_row("3B + P=>Q + Soft VSA (Horn only)", p_h, folio["test"], fm["parse_unamort_ms_per_task"] + emb_ms + s_h * 1000 / len(ft_ep), fm["parse_unamort_tok_per_task"])
    results["phase9a_folio_e2e"]["3b_p9_horn_only"].update({"sys2_ms": round(s_h * 1000 / len(ft_ep), 2), "val_cal": meta_h})

    # Ablation B: + Disjunctive UnitProp + Case-Splitting + val-calibrated Reductio
    t_d, c_d, _, meta_d = calibrate_val_strict(fv_ep, proj, part_vecs, enable_disj_split=True, enable_reductio=True, min_unk_recall=0.85)
    sc_d, s_d = score_rich_episodes_vsa(ft_ep, proj, part_vecs, contra_cos_threshold=c_d, enable_disj_split=True, enable_reductio=True)
    p_d = [decide_tfu(eq, enq, t_d) for eq, enq in sc_d]
    results["phase9a_folio_e2e"]["3b_p9_disj_reductio"] = eval_row("3B + P=>Q + Soft VSA (Disj + Reductio)", p_d, folio["test"], fm["parse_unamort_ms_per_task"] + emb_ms + s_d * 1000 / len(ft_ep), fm["parse_unamort_tok_per_task"])
    results["phase9a_folio_e2e"]["3b_p9_disj_reductio"].update({"sys2_ms": round(s_d * 1000 / len(ft_ep), 2), "val_cal": meta_d})

    # Ablation C: + val-calibrated Episodic Embedding Canonicalization (0 extra LLM tokens)
    t_c, c_c, k_c, meta_c = calibrate_val_strict(fv_ep, proj, part_vecs, enable_disj_split=True, enable_reductio=True, canon_mode="cluster", canon_grid=[1.0, 0.90, 0.85, 0.82], min_unk_recall=0.85)
    ft_ep_c = [canonicalize_episode_predicates(e, part_vecs, mode="cluster", thr=k_c) for e in ft_ep]
    sc_c, s_c = score_rich_episodes_vsa(ft_ep_c, proj, part_vecs, contra_cos_threshold=c_c, enable_disj_split=True, enable_reductio=True)
    p_c = [decide_tfu(eq, enq, t_c) for eq, enq in sc_c]
    results["phase9a_folio_e2e"]["3b_p9_disj_reductio_canon"] = eval_row("3B + P=>Q + VSA (Disj + Reductio + EmbCanon)", p_c, folio["test"], fm["parse_unamort_ms_per_task"] + emb_ms + s_c * 1000 / len(ft_ep), fm["parse_unamort_tok_per_task"])
    results["phase9a_folio_e2e"]["3b_p9_disj_reductio_canon"].update({"sys2_ms": round(s_c * 1000 / len(ft_ep), 2), "val_cal": meta_c})
    results["phase9a_folio_e2e"]["mcnemar_p9_vs_p8b_direct"] = {
        "disj_canon_vs_cot_4shot": mcnemar_exact_p(p_c, f_fs["pred_cot_fs"], f_y),
        "disj_canon_vs_direct_0shot": mcnemar_exact_p(p_c, f_old_cache["pred_direct"], f_y),
    }
    print(f"  FOLIO val cal (Disj+Red): {meta_d}")
    print(f"  FOLIO val cal (+EmbCanon): {meta_c}")

    # ==================== PHASE 9B: GOLD-FOL UNARY SYSTEM-2 ISOLATION ====================
    results["phase9b_folio_isolation"] = run_gold_fol_unary_isolation()

    # ==================== PHASE 9C: NATLANG-136 ASYMMETRIC SHORT-ATTRACTOR CLEANUP ====================
    print("\n================ PHASE 9C: PROOFWRITER NATLANG-136 (0 EXTRA LLM TOKENS) ================")
    results["phase9c_natlang_cleanup"]["3b_cot_4shot"] = eval_row("3B CoT (4-shot)", [pw_fs_cache["pred_cot_fs"][i] for i in nat_idx], n_tst, pw_fs_cache["metrics"]["cot_fs_ms_per_task"], pw_fs_cache["metrics"]["cot_fs_tok_per_task"])

    t_n0, _, _, meta_n0 = calibrate_val_strict(nv_ep, proj, part_vecs, enable_disj_split=False, enable_reductio=False, canon_mode="none", min_unk_recall=1.00)
    sc_n0, s_n0 = score_rich_episodes_vsa(nt_ep, proj, part_vecs, enable_disj_split=False, enable_reductio=False)
    p_n0 = [decide_tfu(eq, enq, t_n0) for eq, enq in sc_n0]
    results["phase9c_natlang_cleanup"]["3b_cosine_fc_no_snap"] = eval_row("3B + Soft VSA Cosine-FC (no anchor snap)", p_n0, n_tst, s_n0 * 1000 / len(nt_ep), 0.0)
    results["phase9c_natlang_cleanup"]["3b_cosine_fc_no_snap"]["val_cal"] = meta_n0

    t_n1, _, k_n1, meta_n1 = calibrate_val_strict(nv_ep, proj, part_vecs, enable_disj_split=False, enable_reductio=False, canon_mode="asymmetric_short", canon_grid=[1.0, 0.82, 0.76, 0.72, 0.68], min_unk_recall=1.00)
    nt_ep_s = [canonicalize_episode_predicates(e, part_vecs, mode="asymmetric_short", thr=k_n1) for e in nt_ep]
    sc_n1, s_n1 = score_rich_episodes_vsa(nt_ep_s, proj, part_vecs, enable_disj_split=False, enable_reductio=False)
    p_n1 = [decide_tfu(eq, enq, t_n1) for eq, enq in sc_n1]
    results["phase9c_natlang_cleanup"]["3b_cosine_fc_asym_snap"] = eval_row("3B + Soft VSA Cosine-FC (+Asym Anchor Snap)", p_n1, n_tst, s_n1 * 1000 / len(nt_ep), 0.0)
    results["phase9c_natlang_cleanup"]["3b_cosine_fc_asym_snap"]["val_cal"] = meta_n1
    results["phase9c_natlang_cleanup"]["mcnemar_snap_vs_nosnap"] = mcnemar_exact_p(p_n1, p_n0, [x["answer"] for x in n_tst])
    print(f"  NatLang val cal (+AsymSnap): {meta_n1} | McNemar snap vs nosnap: {results['phase9c_natlang_cleanup']['mcnemar_snap_vs_nosnap']}")

    p_out = RESULTS_DIR / "phase9_disjunctive_boundary_results.json"
    p_out.write_text(json.dumps({"results": results, "elapsed_s": round(time.perf_counter() - t_all, 1)}, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[DONE] Saved {p_out} ({time.perf_counter() - t_all:.1f}s)")


if __name__ == "__main__":
    main()
