"""
Phase 8B: Real Human-Written FOLIO Benchmark (`experiments/phase8b_folio_human.py`):
  Strict same-model evaluation on official human-authored FOLIO (`tasksource/folio`:
  `val = 60` from train strictly for tau calibration, `test = 203` full official validation split:
   72 True / 62 False / 69 Unknown).

Tests BOTH `Qwen2.5-1.5B-Instruct` (BF16) AND `Qwen2.5-3B-Instruct` (4-bit NF4):
  - Direct (same model)
  - Chain-of-Thought (same model)
  - System-1 1-Sentence Local FOL Parser + Qwen3-Emb + Episodic Cleanup + FHRR -> Continuous Hopfield-IRED System-2
    (with sound classical FOL unary contrapositives `A => B` -> `NOT B => NOT A`!)
  - [Ceiling] Same System-1 Parse -> Symbolic Forward-Chaining

Logs exact accuracy (Overall, True/False/Unknown) AND exact compute metrics (`ms/task`, `gen_tok/task`).

Usage:
  python -X utf8 -u experiments/phase8b_folio_human.py
"""

from __future__ import annotations

import gc
import json
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ebt_jepa import (
    Atom,
    FHRRAtomProjector,
    HopfieldHornDAGPlanner,
    TRUE_ATOM,
    ground_episode,
    parse_canonical_lines,
    verify_symbolic_tfu,
)
from phase8a_proofwriter_500 import (
    SYS_COT,
    SYS_DIRECT,
    calibrate_tfu_tau,
    decide_tfu,
    embed_strings_qwen3,
    extract_tfu,
    load_qwen_model,
    run_batched_llm,
    score_episodes_batched_hopfield,
)

RESULTS_DIR = ROOT / "results"
DATA_PATH = RESULTS_DIR / "folio_real_subset.json"

SYS_FOLIO_PARSE = """Convert ONE natural English premise or conclusion into simple canonical FACT(s) or RULE(s).
Format strictly (1 item per line, no explanations):
- FACT: <Subject> | <short positive predicate> | <+ or ->
- RULE: <P1_subj> | <P1_pred> | <+|-> [; <P2_subj> | <P2_pred> | <+|->] => <C_subj> | <C_pred> | <+|->

Strict Rules:
1. Keep predicates short, canonical, and POSITIVE (strip "not", "never", "no"). Put "-" if negated, "+" if positive.
2. For universal rules ("All ...", "Every ...", "No ...", "People who ...", "If someone ..."), use subject X.
3. For "No A are B", write: RULE: X | is A | + => X | is B | -
4. For "Either A or B" (for entity S or X), write both implications:
   RULE: S | is A | - => S | is B | +
   RULE: S | is B | - => S | is A | +
5. Keep exact named people/places/objects ("Bonnie", "Plato", "Miroslav Venhoda") as concrete subjects.

Examples:
Sentence: All people who regularly drink coffee are dependent on caffeine.
RULE: X | regularly drinks coffee | + => X | is dependent on caffeine | +

Sentence: No one who jokes about being addicted to caffeine is unaware that caffeine is a drug.
RULE: X | jokes about being addicted to caffeine | + => X | is unaware that caffeine is a drug | -

Sentence: Rina is either a student and unaware that caffeine is a drug, or neither a student nor unaware that caffeine is a drug.
RULE: Rina | is a student | + => Rina | is unaware that caffeine is a drug | +
RULE: Rina | is unaware that caffeine is a drug | + => Rina | is a student | +

Sentence: Rina regularly drinks coffee.
FACT: Rina | regularly drinks coffee | +"""


def run_folio_model_stage(
    tag: str,
    model_id: str,
    use_4bit: bool,
    val_items: list[dict[str, Any]],
    test_items: list[dict[str, Any]],
) -> dict[str, Any]:
    cache_path = RESULTS_DIR / f"phase8b_folio_cache_{tag}.json"
    if cache_path.exists():
        print(f"=== [FOLIO STAGE 1-{tag}] LOADING CACHED {model_id} OUTPUTS ({cache_path.name}) ===")
        return json.loads(cache_path.read_text(encoding="utf-8"))

    print(f"\n=== [FOLIO STAGE 1-{tag}] RUNNING {model_id} (4bit={use_4bit}) ON HUMAN-WRITTEN FOLIO (n=203) ===")
    mdl, tok = load_qwen_model(model_id, use_4bit=use_4bit)
    q_prompts = [f"Premises:\n{x['theory']}\n\nConclusion: {x['question']}" for x in test_items]

    raw_dir, tok_dir, s_dir = run_batched_llm(mdl, tok, SYS_DIRECT, q_prompts, batch_size=32, max_new_tokens=12, label=f"FOLIO-{tag}-Dir")
    pred_dir = [extract_tfu(r) for r in raw_dir]

    raw_cot, tok_cot, s_cot = run_batched_llm(mdl, tok, SYS_COT, q_prompts, batch_size=20, max_new_tokens=220, label=f"FOLIO-{tag}-CoT")
    pred_cot = [extract_tfu(r) for r in raw_cot]

    uniq_sents: list[str] = []
    seen_s: set[str] = set()
    for item in val_items + test_items:
        for s in list(item["premises_lines"]) + [item["question"].strip()]:
            if s and s not in seen_s:
                seen_s.add(s)
                uniq_sents.append(s)
    print(f"  [FOLIO-{tag}-Parser] Unique premise/conclusion lines across val(60)+test(203): {len(uniq_sents)}")
    parsed_outs, parsed_toks, s_parse = run_batched_llm(
        mdl, tok, SYS_FOLIO_PARSE, [f"Sentence: {s}" for s in uniq_sents],
        batch_size=24, max_new_tokens=80, label=f"FOLIO-{tag}-Prs",
    )
    sent_map = dict(zip(uniq_sents, parsed_outs))
    sent_tok_map = dict(zip(uniq_sents, parsed_toks))

    n_test = len(test_items)
    ms_per_sent = (s_parse * 1000.0) / max(1, len(uniq_sents))
    unamort_tok = float(np.mean([sum(sent_tok_map.get(s, 14) for s in list(x["premises_lines"]) + [x["question"].strip()]) for x in test_items]))
    unamort_ms = float(np.mean([len(x["premises_lines"]) + 1 for x in test_items])) * ms_per_sent
    test_uniq = {s for x in test_items for s in list(x["premises_lines"]) + [x["question"].strip()] if s}
    amort_tok = float(sum(sent_tok_map.get(s, 14) for s in test_uniq)) / n_test
    amort_ms = (len(test_uniq) * ms_per_sent) / n_test

    del mdl, tok
    gc.collect()
    torch.cuda.empty_cache()

    cache = {
        "model_id": model_id,
        "use_4bit": use_4bit,
        "pred_direct": pred_dir,
        "pred_cot": pred_cot,
        "sent_parse_map": sent_map,
        "metrics": {
            "direct_ms_per_task": round((s_dir * 1000.0) / n_test, 1),
            "direct_tok_per_task": round(float(np.mean(tok_dir)), 1),
            "cot_ms_per_task": round((s_cot * 1000.0) / n_test, 1),
            "cot_tok_per_task": round(float(np.mean(tok_cot)), 1),
            "parse_unamort_ms_per_task": round(unamort_ms, 1),
            "parse_unamort_tok_per_task": round(unamort_tok, 1),
            "parse_amort_ms_per_task": round(amort_ms, 1),
            "parse_amort_tok_per_task": round(amort_tok, 1),
        },
    }
    cache_path.write_text(json.dumps(cache, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"  [Saved] {cache_path} | metrics={cache['metrics']}")
    return cache


def build_folio_episodes(items: list[dict[str, Any]], sent_map: dict[str, str], *, add_contrapositive: bool = True) -> list[dict[str, Any]]:
    eps: list[dict[str, Any]] = []
    for item in items:
        raw_f, raw_r = [], []
        for s in item["premises_lines"]:
            fl, rl = parse_canonical_lines(sent_map.get(s, ""))
            raw_f.extend(fl)
            raw_r.extend(rl)
        q_f, _ = parse_canonical_lines(sent_map.get(item["question"].strip(), ""))
        q_atom = q_f[0] if q_f else ("unknown", item["question"].strip().lower(), 0)

        # In classical First-Order Logic (FOLIO), unary A => B soundly implies contrapositive NOT B => NOT A!
        if add_contrapositive:
            extra_r: list[tuple[list[Atom], Atom]] = []
            for prems, concl in raw_r:
                if len(prems) == 1:
                    p0 = prems[0]
                    extra_r.append(([(concl[0], concl[1], 1 - concl[2])], (p0[0], p0[1], 1 - p0[2])))
            raw_r = raw_r + extra_r

        ep = ground_episode(raw_f, raw_r, q_atom)
        ep["answer"] = item["answer"]
        eps.append(ep)
    return eps


def eval_folio_row(name: str, preds: list[str], items: list[dict[str, Any]], ms_per_task: float, tok_per_task: float) -> dict[str, Any]:
    y_true = [x["answer"] for x in items]
    overall = round(float(np.mean([p == y for p, y in zip(preds, y_true)]) * 100.0), 1)
    by_ans = {a: round(float(np.mean([p == y for p, y in zip(preds, y_true) if y == a]) * 100.0), 1) for a in ("True", "False", "Unknown")}
    print(
        f"  [{name:42s}] Overall={overall:5.1f}% | T/F/U={by_ans['True']:.1f}/{by_ans['False']:.1f}/{by_ans['Unknown']:.1f} | "
        f"ms={ms_per_task:5.0f} | tok={tok_per_task:5.1f}"
    )
    return {
        "overall_pct": overall,
        "by_answer": by_ans,
        "ms_per_task": round(ms_per_task, 1),
        "tok_per_task": round(tok_per_task, 1),
    }


def main() -> None:
    t_all = time.perf_counter()
    data = json.loads(DATA_PATH.read_text(encoding="utf-8"))
    val_items, test_items = data["val"], data["test"]
    print(f"[DATA] Human-Written FOLIO: val={len(val_items)}, test={len(test_items)} ({dict(Counter(x['answer'] for x in test_items))})")

    c15 = run_folio_model_stage("1p5b", "Qwen/Qwen2.5-1.5B-Instruct", False, val_items, test_items)
    c30 = run_folio_model_stage("3b", "Qwen/Qwen2.5-3B-Instruct", True, val_items, test_items)

    v15, t15 = build_folio_episodes(val_items, c15["sent_parse_map"]), build_folio_episodes(test_items, c15["sent_parse_map"])
    v30, t30 = build_folio_episodes(val_items, c30["sent_parse_map"]), build_folio_episodes(test_items, c30["sent_parse_map"])

    part_vecs, emb_s = embed_strings_qwen3(v15 + t15 + v30 + t30)
    emb_ms_per_task = (emb_s * 1000.0) / float(len(test_items) * 2)
    proj = FHRRAtomProjector(d_emb=next(iter(part_vecs.values())).numel(), d_freq=128, seed=7070).to("cuda")
    pl = HopfieldHornDAGPlanner(beta_start=4.0, beta_end=4.0, use_pairwise_bridge=True)

    print("\n================ STAGE 3: CONTINUOUS HOPFIELD-IRED SYSTEM-2 ON HUMAN-WRITTEN FOLIO ================")
    results: dict[str, Any] = {}
    for tag, lbl, cache, v_ep, t_ep in (
        ("1p5b", "Qwen2.5-1.5B", c15, v15, t15),
        ("3b", "Qwen2.5-3B", c30, v30, t30),
    ):
        val_raw, _ = score_episodes_batched_hopfield(v_ep, pl, proj, part_vecs, max_depth=4, n_gd=50, n_restarts=24, batch_size=32)
        val_sc = [(eq, enq, ep["answer"]) for (eq, enq, _, _), ep in zip(val_raw, v_ep)]
        # On FOLIO, calibrate threshold maximizing balanced 3-class macro accuracy on val (with Unknown >= 50% safety floor!)
        tau = calibrate_tfu_tau(val_sc, min_unk_recall=0.65)

        tst_raw, s_sys2 = score_episodes_batched_hopfield(t_ep, pl, proj, part_vecs, max_depth=4, n_gd=50, n_restarts=24, batch_size=32)
        sys2_preds = [decide_tfu(eq, enq, tau) for eq, enq, _, _ in tst_raw]
        ora_preds = [verify_symbolic_tfu(ep, max_depth=6) for ep in t_ep]
        sys2_ms = (s_sys2 * 1000.0) / len(test_items)

        m = cache["metrics"]
        print(f"\n--- {lbl} on FOLIO (val tau={tau:.3f}, Hopfield Sys2={sys2_ms:.1f} ms/task) ---")
        results[f"{tag}_direct"] = eval_folio_row(f"{lbl} Direct", cache["pred_direct"], test_items, m["direct_ms_per_task"], m["direct_tok_per_task"])
        results[f"{tag}_cot"] = eval_folio_row(f"{lbl} CoT", cache["pred_cot"], test_items, m["cot_ms_per_task"], m["cot_tok_per_task"])
        results[f"{tag}_ebt_jepa"] = eval_folio_row(
            f"{lbl} + EBT-JEPA (Ours)",
            sys2_preds,
            test_items,
            m["parse_amort_ms_per_task"] + emb_ms_per_task + sys2_ms,
            m["parse_amort_tok_per_task"],
        )
        results[f"{tag}_ebt_jepa"]["unamort_ms_per_task"] = round(m["parse_unamort_ms_per_task"] + emb_ms_per_task + sys2_ms, 1)
        results[f"{tag}_ebt_jepa"]["unamort_tok_per_task"] = m["parse_unamort_tok_per_task"]
        results[f"{tag}_ebt_jepa"]["sys2_only_ms_per_task"] = round(sys2_ms, 1)
        results[f"{tag}_ebt_jepa"]["tau"] = round(tau, 3)
        results[f"{tag}_symbolic_ceiling"] = eval_folio_row(f"{lbl} [Ceiling] Symbolic", ora_preds, test_items, m["parse_amort_ms_per_task"], m["parse_amort_tok_per_task"])

    p_out = RESULTS_DIR / "phase8b_folio_human_results.json"
    p_out.write_text(json.dumps({"n_val": len(val_items), "n_test": len(test_items), "results": results, "elapsed_s": round(time.perf_counter() - t_all, 1)}, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[DONE] Saved {p_out} ({time.perf_counter() - t_all:.1f}s)")


if __name__ == "__main__":
    main()
