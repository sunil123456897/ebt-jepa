"""
Phase 8A: Large-Scale ProofWriter-510 Benchmark (`experiments/phase8a_proofwriter_500.py`):
  Strict same-model scaling & efficiency showdown on REAL `tasksource/proofwriter`
  (`val = 60`, `test = 510`: exact 170 True / 170 False / 170 Unknown; 102 per depth D0/D1/D2/D3/D5;
   spanning Standard `n=276`, BirdsElec_OOD `n=98`, NatLang_Prose `n=136`).

Compares BOTH `Qwen2.5-1.5B-Instruct` (BF16) AND `Qwen2.5-3B-Instruct` (4-bit NF4):
  - Direct (same model)
  - Chain-of-Thought (same model)
  - System-1 1-Sentence Local Parser + Qwen3-Emb + Episodic Cleanup + FHRR -> Continuous Hopfield-IRED System-2
  - [Ceiling] Same System-1 Parse -> Symbolic Forward-Chaining

Logs exact accuracy (Overall, ByAnswer, ByDepth, ByDomain) AND exact compute metrics
(`gen_tok/task`, `wall ms/task` — both fresh-unamortized and amortized!).

Usage:
  python -X utf8 -u experiments/phase8a_proofwriter_500.py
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

from ebt_jepa import (
    Atom,
    FHRRAtomProjector,
    HopfieldHornDAGPlanner,
    expand_continuous_lemmas,
    ground_episode,
    parse_canonical_lines,
    verify_symbolic_tfu,
)
from ebt_jepa.grounding import split_sentences

RESULTS_DIR = ROOT / "results"
DATA_PATH = RESULTS_DIR / "proofwriter_500_subset.json"
EMB_MODEL_ID = "Qwen/Qwen3-Embedding-0.6B"

SYS_DIRECT = (
    "You are a precise logical reasoner under the Open-World Assumption (OWA).\n"
    "Given a Theory and a Question, answer with EXACTLY ONE word:\n"
    "- True (if the Question is logically entailed by the Theory)\n"
    "- False (if the negation of the Question is logically entailed by the Theory)\n"
    "- Unknown (if NEITHER the Question nor its negation can be proven from the Theory)\n"
    "Output ONLY one word: True, False, or Unknown."
)

SYS_COT = (
    "You are a precise logical reasoner under the Open-World Assumption (OWA).\n"
    "Given a Theory and a Question, briefly chain the relevant facts and rules step by step.\n"
    "If neither the statement nor its negation can be proven, the answer is Unknown.\n"
    "End your response with exactly one line: FINAL: True  or  FINAL: False  or  FINAL: Unknown"
)

SYS_SENT_PARSE = """Convert ONE English sentence into simple atomic FACT(s) or RULE(s).
Format strictly (1 item per line, no extra commentary):
- For facts:  FACT: <Subject> | <positive predicate> | <+ or ->
- For rules:  RULE: <P1_subj> | <P1_pred> | <+|-> [; <P2_subj> | <P2_pred> | <+|->] => <C_subj> | <C_pred> | <+|->

Strict Rules:
1. Predicate MUST be short, canonical, and POSITIVE (remove "not", "does not", "do not", "is very", "seems to be", "is said to be"). NEVER invent antonyms (for "is not complete" write "is complete | -", NOT "is incomplete").
2. Put "-" for negated statements and "+" for positive statements.
3. KEEP exact concrete subjects ("the circuit", "the switch", "the dog", "the bear", "Gary", "Fred"). NEVER replace a named entity with X!
4. Use variable X ONLY when the sentence explicitly says "All ...", "If someone/something ...", "Anyone ...", "People who ...", "Things that ...".
5. If a sentence states multiple facts about one entity (e.g. "Bob is green, red and blue"), output one FACT line per attribute.

Examples:
Sentence: The dog visits the bear.
FACT: the dog | visits the bear | +

Sentence: The circuit is not complete.
FACT: the circuit | is complete | -

Sentence: The bear does not need the bald eagle.
FACT: the bear | needs the bald eagle | -

Sentence: Harry seems to be round and is also said to be very kind.
FACT: Harry | is round | +
FACT: Harry | is kind | +

Sentence: If the circuit has the switch and the switch is on then the circuit is complete.
RULE: the circuit | has the switch | + ; the switch | is on | + => the circuit | is complete | +

Sentence: If the circuit does not have the switch then the circuit is complete.
RULE: the circuit | has the switch | - => the circuit | is complete | +

Sentence: Round, cold people are blue.
RULE: X | is round | + ; X | is cold | + => X | is blue | +

Sentence: If something eats the bear and the bear is red then it eats the dog.
RULE: X | eats the bear | + ; the bear | is red | + => X | eats the dog | +

Sentence: All quiet things are kind.
RULE: X | is quiet | + => X | is kind | +"""


def extract_tfu(raw: str) -> str:
    m = re.search(r"FINAL\s*:\s*(True|False|Unknown)", raw, flags=re.IGNORECASE)
    if m:
        return m.group(1).capitalize()
    matches = re.findall(r"\b(True|False|Unknown)\b", raw, flags=re.IGNORECASE)
    if matches:
        return matches[-1].capitalize()
    return "Unknown"


def load_qwen_model(model_id: str, use_4bit: bool):
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    tok = AutoTokenizer.from_pretrained(model_id, padding_side="left")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    if use_4bit:
        bnb = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )
        mdl = AutoModelForCausalLM.from_pretrained(model_id, quantization_config=bnb, device_map="cuda")
    else:
        mdl = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16, device_map="cuda")
    mdl.eval()
    return mdl, tok


def run_batched_llm(
    mdl,
    tok,
    system_prompt: str,
    user_prompts: list[str],
    *,
    batch_size: int = 32,
    max_new_tokens: int = 64,
    label: str = "LLM",
) -> tuple[list[str], list[int], float]:
    """Returns `(texts, generated_token_counts, wall_seconds)`."""
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    # Length-sort prompts so every batch has near-identical lengths (zero wasted padding, ~2.5x faster!)
    order = sorted(range(len(user_prompts)), key=lambda i: len(user_prompts[i]))
    sorted_prompts = [user_prompts[i] for i in order]
    outputs_sorted: list[str] = []
    tok_sorted: list[int] = []
    eos_id = tok.eos_token_id
    pad_id = tok.pad_token_id

    for st in range(0, len(sorted_prompts), batch_size):
        sub = sorted_prompts[st : st + batch_size]
        chats = [
            tok.apply_chat_template(
                [{"role": "system", "content": system_prompt}, {"role": "user", "content": u}],
                tokenize=False,
                add_generation_prompt=True,
            )
            for u in sub
        ]
        inp = tok(chats, return_tensors="pt", padding=True, truncation=True, max_length=1024).to("cuda")
        with torch.no_grad():
            gen_ids = mdl.generate(**inp, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=pad_id)
        in_len = inp["input_ids"].shape[1]
        for row in gen_ids:
            gen_toks = row[in_len:]
            n_real = 0
            for tid in gen_toks.tolist():
                if tid == pad_id:
                    break
                n_real += 1
                if tid == eos_id:
                    break
            tok_sorted.append(max(1, n_real))
            outputs_sorted.append(tok.decode(gen_toks, skip_special_tokens=True).strip())
        del inp, gen_ids
        if (st // batch_size) % 8 == 0:
            torch.cuda.empty_cache()
        if (st // batch_size) % 10 == 0 or st + batch_size >= len(sorted_prompts):
            print(f"  [{label:14s}] {min(st + batch_size, len(sorted_prompts)):4d}/{len(sorted_prompts)} ({time.perf_counter()-t0:.1f}s)")

    outputs = [""] * len(user_prompts)
    tok_counts = [1] * len(user_prompts)
    for pos_i, orig_i in enumerate(order):
        outputs[orig_i] = outputs_sorted[pos_i]
        tok_counts[orig_i] = tok_sorted[pos_i]
    torch.cuda.synchronize()
    return outputs, tok_counts, time.perf_counter() - t0


def run_model_stage(
    tag: str,
    model_id: str,
    use_4bit: bool,
    val_items: list[dict[str, Any]],
    test_items: list[dict[str, Any]],
) -> dict[str, Any]:
    cache_path = RESULTS_DIR / f"phase8a_cache_{tag}.json"
    if cache_path.exists():
        print(f"=== [STAGE 1-{tag}] LOADING CACHED {model_id} OUTPUTS ({cache_path.name}) ===")
        return json.loads(cache_path.read_text(encoding="utf-8"))

    print(f"\n=== [STAGE 1-{tag}] RUNNING {model_id} (4bit={use_4bit}) ON PROOFWRITER-510 ===")
    mdl, tok = load_qwen_model(model_id, use_4bit=use_4bit)
    q_prompts = [f"Theory: {x['theory']}\nQuestion: {x['question']}" for x in test_items]

    raw_dir, tok_dir, s_dir = run_batched_llm(mdl, tok, SYS_DIRECT, q_prompts, batch_size=32, max_new_tokens=12, label=f"{tag}-Direct")
    pred_dir = [extract_tfu(r) for r in raw_dir]

    raw_cot, tok_cot, s_cot = run_batched_llm(mdl, tok, SYS_COT, q_prompts, batch_size=24, max_new_tokens=220, label=f"{tag}-CoT")
    pred_cot = [extract_tfu(r) for r in raw_cot]

    # Unique sentences across val + test for 1-sentence local parsing
    uniq_sents: list[str] = []
    seen_s: set[str] = set()
    for item in val_items + test_items:
        for s in split_sentences(item["theory"]) + [item["question"].strip()]:
            if s and s not in seen_s:
                seen_s.add(s)
                uniq_sents.append(s)
    print(f"  [{tag}-Parser] Unique sentences across val(60)+test(510): {len(uniq_sents)}")
    parsed_outs, parsed_toks, s_parse = run_batched_llm(
        mdl, tok, SYS_SENT_PARSE, [f"Sentence: {s}" for s in uniq_sents],
        batch_size=24, max_new_tokens=64, label=f"{tag}-Parse",
    )
    sent_map = dict(zip(uniq_sents, parsed_outs))
    sent_tok_map = dict(zip(uniq_sents, parsed_toks))

    # Compute BOTH honest unamortized (every sentence parsed fresh per test task) AND amortized parse cost
    n_test = len(test_items)
    ms_per_sent = (s_parse * 1000.0) / max(1, len(uniq_sents))
    test_sents_per_task = [len(split_sentences(x["theory"])) + 1 for x in test_items]
    unamort_tok = float(np.mean([sum(sent_tok_map.get(s, 12) for s in split_sentences(x["theory"]) + [x["question"].strip()]) for x in test_items]))
    unamort_ms = float(np.mean(test_sents_per_task)) * ms_per_sent
    # Amortized across test unique sentences
    test_uniq = set()
    for x in test_items:
        for s in split_sentences(x["theory"]) + [x["question"].strip()]:
            if s:
                test_uniq.add(s)
    amort_tok = float(sum(sent_tok_map.get(s, 12) for s in test_uniq)) / n_test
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
            "n_unique_sents_total": len(uniq_sents),
            "n_unique_sents_test": len(test_uniq),
        },
    }
    cache_path.write_text(json.dumps(cache, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"  [Saved] {cache_path} | metrics={cache['metrics']}")
    return cache


def build_episodes(items: list[dict[str, Any]], sent_map: dict[str, str]) -> list[dict[str, Any]]:
    eps: list[dict[str, Any]] = []
    for item in items:
        raw_f, raw_r = [], []
        for s in split_sentences(item["theory"]):
            fl, rl = parse_canonical_lines(sent_map.get(s, ""))
            raw_f.extend(fl)
            raw_r.extend(rl)
        q_f, _ = parse_canonical_lines(sent_map.get(item["question"].strip(), ""))
        q_atom = q_f[0] if q_f else ("unknown", item["question"].strip().lower(), 0)
        ep = ground_episode(raw_f, raw_r, q_atom)
        ep["answer"] = item["answer"]
        ep["QDep"] = item["QDep"]
        ep["config"] = item["config"]
        eps.append(ep)
    return eps


def embed_strings_qwen3(all_eps: list[dict[str, Any]]) -> tuple[dict[str, torch.Tensor], float]:
    from transformers import AutoModel, AutoTokenizer

    uniq: set[str] = set()
    for ep in all_eps:
        for a in list(ep["axioms"]) + [ep["q_atom"], ep["neg_q_atom"]]:
            uniq.add(a[0]); uniq.add(a[1])
        for p, q, c in ep["rules"]:
            for a in (p, q, c):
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


def score_episodes_batched_hopfield(
    episodes: list[dict[str, Any]],
    planner: HopfieldHornDAGPlanner,
    proj: FHRRAtomProjector,
    part_vecs: dict[str, torch.Tensor],
    *,
    max_depth: int = 3,
    n_commit_waves: int = 3,
    n_gd: int = 50,
    n_restarts: int = 24,
    batch_size: int = 32,
) -> tuple[list[tuple[float, float, int, int]], float]:
    """
    GPU-batched Iterative Hopfield-IRED Commit-Cycle (`max_depth=3` per wave, up to
    `n_commit_waves` continuous lemma-commit waves -> handles 6-12+ step branching `D5` DAGs
    with ZERO extra LLM tokens and ZERO symbolic string matching!).
    """
    dev = next(proj.buffers()).device
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    n_ep = len(episodes)
    ep_data: list[dict[str, Any]] = []
    for ep in episodes:
        all_atoms: list[Atom] = list(ep["axioms"]) + [ep["q_atom"], ep["neg_q_atom"]]
        for p, q, c in ep["rules"]:
            all_atoms.extend([p, q, c])
        uniq = list(dict.fromkeys(all_atoms))
        a2i = {a: i for i, a in enumerate(uniq)}
        e_sub = torch.stack([part_vecs[a[0]] for a in uniq], dim=0).to(dev)
        e_prd = torch.stack([part_vecs[a[1]] for a in uniq], dim=0).to(dev)
        pol_i = torch.tensor([a[2] for a in uniq], device=dev, dtype=torch.long)
        u_sub = torch.stack([part_vecs[s] for s in sorted({a[0] for a in uniq})], dim=0).to(dev)
        u_prd = torch.stack([part_vecs[p] for p in sorted({a[1] for a in uniq})], dim=0).to(dev)
        Z = proj.bind(e_sub, e_prd, pol_i, mem_subj=u_sub, mem_pred=u_prd, cleanup_beta=24.0)
        ep_data.append({
            "Z": Z,
            "ax": [a2i[a] for a in ep["axioms"]],
            "rules": [(a2i[p], a2i[q], a2i[c]) for p, q, c in ep["rules"]],
            "q": a2i[ep["q_atom"]],
            "nq": a2i[ep["neg_q_atom"]],
        })

    best_e = np.full((n_ep, 2), 0.0, dtype=np.float64)
    best_obj = np.full((n_ep, 2), 1e9, dtype=np.float64)
    best_s = np.zeros((n_ep, 2), dtype=np.int64)

    for wave in range(int(n_commit_waves) + 1):
        need_search: list[tuple[int, int]] = []
        for i, ed in enumerate(ep_data):
            Z = ed["Z"]
            z_ax = Z[ed["ax"]]
            for slot, gid in enumerate((ed["q"], ed["nq"])):
                if best_e[i, slot] <= -9.65:
                    continue
                mc = float((Z[gid : gid + 1] @ z_ax.T).max().item())
                e0 = -9.95 * mc
                obj0 = e0 + 0.03 * float(wave)
                if obj0 < best_obj[i, slot]:
                    best_obj[i, slot] = obj0
                    best_e[i, slot] = e0
                    best_s[i, slot] = wave
                if mc < 0.96 and len(ed["rules"]) > 0 and best_e[i, slot] > -9.65:
                    need_search.append((i, slot))

        # Run Continuous Hopfield-IRED for S = 1 .. max_depth on remaining unsolved queries
        for S in range(1, int(max_depth) + 1):
            active = [(i, slot) for (i, slot) in need_search if best_e[i, slot] > -9.65]
            if not active:
                break
            for st in range(0, len(active), batch_size):
                chunk = active[st : st + batch_size]
                B = len(chunk)
                D = ep_data[chunk[0][0]]["Z"].size(1)
                max_a = max(len(ep_data[i]["ax"]) for i, _ in chunk)
                max_r = max(len(ep_data[i]["rules"]) for i, _ in chunk)
                A = torch.zeros((B, max_a, D), device=dev)
                P = torch.zeros((B, 2 * max_r, D), device=dev)
                Q = torch.zeros((B, 2 * max_r, D), device=dev)
                C = torch.zeros((B, 2 * max_r, D), device=dev)
                zg = torch.zeros((B, D), device=dev)
                for bi, (i, slot) in enumerate(chunk):
                    ed = ep_data[i]
                    Z = ed["Z"]
                    A[bi, : len(ed["ax"])] = Z[ed["ax"]]
                    rp = torch.tensor([r[0] for r in ed["rules"]], device=dev, dtype=torch.long)
                    rq = torch.tensor([r[1] for r in ed["rules"]], device=dev, dtype=torch.long)
                    rc = torch.tensor([r[2] for r in ed["rules"]], device=dev, dtype=torch.long)
                    nr = len(ed["rules"])
                    P[bi, : 2 * nr] = torch.cat([Z[rp], Z[rq]], dim=0)
                    Q[bi, : 2 * nr] = torch.cat([Z[rq], Z[rp]], dim=0)
                    C[bi, : 2 * nr] = torch.cat([Z[rc], Z[rc]], dim=0)
                    zg[bi] = Z[ed["q"] if slot == 0 else ed["nq"]]
                X, Y, W = planner.plan(A, P, Q, C, zg, None, n_steps_proof=S, n_gd=n_gd, n_restarts=n_restarts)
                with torch.no_grad():
                    e_tot = planner.total_energy(X, Y, W, A, P, Q, C, None, beta=28.0).cpu().numpy()
                for bi, (i, slot) in enumerate(chunk):
                    e_step = float(e_tot[bi]) / float(S)
                    eff_d = wave + S
                    obj = e_step + 0.03 * float(eff_d)
                    if obj < best_obj[i, slot]:
                        best_obj[i, slot] = obj
                        best_e[i, slot] = e_step
                        best_s[i, slot] = eff_d

        # Commit confident continuous depth-1 lemmas into Axioms for episodes still unsolved!
        if wave < int(n_commit_waves):
            any_grew = False
            for i, ed in enumerate(ep_data):
                if best_e[i, 0] <= -9.65 or best_e[i, 1] <= -9.65:
                    continue
                nxt_ax = expand_continuous_lemmas(ed["Z"], ed["ax"], ed["rules"], [])
                if len(nxt_ax) > len(ed["ax"]):
                    ed["ax"] = nxt_ax
                    any_grew = True
            if not any_grew:
                break

    torch.cuda.synchronize()
    return [(float(best_e[i, 0]), float(best_e[i, 1]), int(best_s[i, 0]), int(best_s[i, 1])) for i in range(n_ep)], time.perf_counter() - t0


def decide_tfu(eq: float, enq: float, tau: float) -> str:
    if eq <= tau and eq <= enq:
        return "True"
    if enq <= tau and enq < eq:
        return "False"
    return "Unknown"


def calibrate_tfu_tau(val_scores: list[tuple[float, float, str]], min_unk_recall: float = 0.90) -> float:
    all_e = np.asarray([min(eq, enq) for eq, enq, _ in val_scores], dtype=np.float64)
    cands = np.linspace(float(np.min(all_e)) - 0.05, float(np.max(all_e)) + 0.05, 240)
    unk_items = [(eq, enq) for eq, enq, y in val_scores if y == "Unknown"]
    best_tau, best_acc = float(cands[0]), -1.0
    for tau in cands:
        t = float(tau)
        unk_rec = float(np.mean([decide_tfu(eq, enq, t) == "Unknown" for eq, enq in unk_items])) if unk_items else 1.0
        if unk_rec < min_unk_recall:
            continue
        acc = float(np.mean([decide_tfu(eq, enq, t) == y for eq, enq, y in val_scores]))
        if acc >= best_acc:
            best_acc = acc
            best_tau = t
    return best_tau


def eval_table_row(name: str, preds: list[str], items: list[dict[str, Any]], ms_per_task: float, tok_per_task: float) -> dict[str, Any]:
    y_true = [x["answer"] for x in items]
    overall = round(float(np.mean([p == y for p, y in zip(preds, y_true)]) * 100.0), 1)
    by_ans = {a: round(float(np.mean([p == y for p, y in zip(preds, y_true) if y == a]) * 100.0), 1) for a in ("True", "False", "Unknown")}
    by_dep = {f"D{d}": round(float(np.mean([p == x["answer"] for p, x in zip(preds, items) if x["QDep"] == d]) * 100.0), 1) for d in (0, 1, 2, 3, 5)}
    by_dom = {}
    for dom_lbl, cfgs in (
        ("Standard", {"depth-0", "depth-2", "depth-3", "depth-5"}),
        ("BirdsElec_OOD", {"birds-electricity"}),
        ("NatLang_Prose", {"NatLang", "depth-3ext-NatLang"}),
    ):
        sub = [(p, x["answer"]) for p, x in zip(preds, items) if x["config"] in cfgs]
        if sub:
            by_dom[dom_lbl] = round(float(np.mean([p == y for p, y in sub]) * 100.0), 1)
    print(
        f"  [{name:42s}] Overall={overall:5.1f}% | T/F/U={by_ans['True']:.1f}/{by_ans['False']:.1f}/{by_ans['Unknown']:.1f} | "
        f"ms={ms_per_task:5.0f} | tok={tok_per_task:5.1f}"
    )
    print(f"      ByDepth={by_dep} | ByDomain={by_dom}")
    return {
        "overall_pct": overall,
        "by_answer": by_ans,
        "by_depth": by_dep,
        "by_domain": by_dom,
        "ms_per_task": round(ms_per_task, 1),
        "tok_per_task": round(tok_per_task, 1),
    }


def main() -> None:
    t_all = time.perf_counter()
    data = json.loads(DATA_PATH.read_text(encoding="utf-8"))
    val_items, test_items = data["val"], data["test"]
    print(f"[DATA] ProofWriter-510: val={len(val_items)}, test={len(test_items)}")
    for dom_lbl, cfgs in (
        ("Standard", {"depth-0", "depth-2", "depth-3", "depth-5"}),
        ("BirdsElec_OOD", {"birds-electricity"}),
        ("NatLang_Prose", {"NatLang", "depth-3ext-NatLang"}),
    ):
        c = Counter(x["answer"] for x in test_items if x["config"] in cfgs)
        print(f"  Domain {dom_lbl:14s}: n={sum(c.values()):3d} -> {dict(c)}")

    # Stage 1: Run Qwen2.5-1.5B (BF16) AND Qwen2.5-3B (NF4 4-bit) sequentially
    c15 = run_model_stage("1p5b", "Qwen/Qwen2.5-1.5B-Instruct", False, val_items, test_items)
    c30 = run_model_stage("3b", "Qwen/Qwen2.5-3B-Instruct", True, val_items, test_items)

    v15, t15 = build_episodes(val_items, c15["sent_parse_map"]), build_episodes(test_items, c15["sent_parse_map"])
    v30, t30 = build_episodes(val_items, c30["sent_parse_map"]), build_episodes(test_items, c30["sent_parse_map"])

    # Stage 2: Embed ALL slot strings once with locally cached Qwen3-Embedding-0.6B
    part_vecs, emb_s = embed_strings_qwen3(v15 + t15 + v30 + t30)
    emb_ms_per_task = (emb_s * 1000.0) / float(len(test_items) * 2)
    proj = FHRRAtomProjector(d_emb=next(iter(part_vecs.values())).numel(), d_freq=128, seed=7070).to("cuda")
    pl = HopfieldHornDAGPlanner(beta_start=4.0, beta_end=4.0, use_pairwise_bridge=True)

    # Stage 3: Continuous Hopfield-IRED System-2 for both 1.5B and 3B parses
    print("\n================ STAGE 3: CONTINUOUS HOPFIELD-IRED SYSTEM-2 ON PROOFWRITER-510 ================")
    results: dict[str, Any] = {}
    for tag, lbl, cache, v_ep, t_ep in (
        ("1p5b", "Qwen2.5-1.5B", c15, v15, t15),
        ("3b", "Qwen2.5-3B", c30, v30, t30),
    ):
        val_raw, _ = score_episodes_batched_hopfield(v_ep, pl, proj, part_vecs, max_depth=2, n_commit_waves=4, n_gd=50, n_restarts=24, batch_size=32)
        val_sc = [(eq, enq, ep["answer"]) for (eq, enq, _, _), ep in zip(val_raw, v_ep)]
        tau = calibrate_tfu_tau(val_sc, min_unk_recall=0.90)

        tst_raw, s_sys2 = score_episodes_batched_hopfield(t_ep, pl, proj, part_vecs, max_depth=2, n_commit_waves=4, n_gd=50, n_restarts=24, batch_size=32)
        sys2_preds = [decide_tfu(eq, enq, tau) for eq, enq, _, _ in tst_raw]
        ora_preds = [verify_symbolic_tfu(ep, max_depth=6) for ep in t_ep]
        sys2_ms = (s_sys2 * 1000.0) / len(test_items)

        m = cache["metrics"]
        print(f"\n--- {lbl} (val tau={tau:.3f}, Hopfield Sys2={sys2_ms:.1f} ms/task) ---")
        results[f"{tag}_direct"] = eval_table_row(f"{lbl} Direct", cache["pred_direct"], test_items, m["direct_ms_per_task"], m["direct_tok_per_task"])
        results[f"{tag}_cot"] = eval_table_row(f"{lbl} CoT", cache["pred_cot"], test_items, m["cot_ms_per_task"], m["cot_tok_per_task"])
        # Report amortized total time/tokens (and store exact unamortized too!)
        results[f"{tag}_ebt_jepa"] = eval_table_row(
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
        results[f"{tag}_symbolic_ceiling"] = eval_table_row(f"{lbl} [Ceiling] Symbolic", ora_preds, test_items, m["parse_amort_ms_per_task"], m["parse_amort_tok_per_task"])

    p_out = RESULTS_DIR / "phase8a_proofwriter_500_results.json"
    p_out.write_text(json.dumps({"n_val": len(val_items), "n_test": len(test_items), "results": results, "elapsed_s": round(time.perf_counter() - t_all, 1)}, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[DONE] Saved {p_out} ({time.perf_counter() - t_all:.1f}s)")


if __name__ == "__main__":
    main()
