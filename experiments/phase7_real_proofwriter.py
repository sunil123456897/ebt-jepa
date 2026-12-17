"""
Phase 7 Real-World ProofWriter Benchmark (`phase7_real_proofwriter.py`):
  Head-to-head evaluation on REAL `tasksource/proofwriter` OWA (`True / False / Unknown`,
  depths `QDep in {0, 1, 2, 3, 5}`, spanning Standard ProofWriter, `birds-electricity` OOD,
  and crowdsourced `NatLang` paraphrases)!

Compares 5 systems on the EXACT SAME frozen real ProofWriter test set (`n = 116`, strictly
val-calibrated threshold `tau` on separate `val` split `n = 45`):
  1. `Qwen2.5-1.5B-Instruct (Direct)` — Pretrained System-1 LLM answering directly.
  2. `Qwen2.5-1.5B-Instruct (CoT)`    — Same System-1 LLM with Chain-of-Thought reasoning.
  3. `System-1 + Raw Qwen3-Emb (NO Cleanup/FHRR) -> Hopfield System-2` — Ablation exposing
     why raw pretrained embeddings (`cos(P, NOT P) ~ 0.88`) collapse in continuous EBM.
  4. `System-1 + Qwen3-Emb + Episodic Cleanup + FHRR -> Continuous Hopfield-IRED System-2 (OURS)`:
     - Same `Qwen2.5-1.5B-Instruct` used ONLY as a 1-sentence local linguistic parser (ZERO
       multi-step reasoning!).
     - Locally cached `Qwen/Qwen3-Embedding-0.6B` + 1-Step Episodic Hopfield Cleanup +
       FHRR / Bochner Fourier Phase-Binding (`cos(P, NOT P) ~ 0.0`, `cos(swap) ~ 0.0`).
     - Continuous Hopfield-IRED Horn-DAG System-2 (`0` BFS, `0` Prolog!) testing BOTH `Q`
       and `NOT Q` across depths `S in {0, 1, 2, 3, 4, 5}` -> `True / False / Unknown`!
  5. `Diagnostic Ceiling: Same System-1 parse -> Symbolic Forward-Chaining` — isolates
     System-1 parsing fidelity from System-2 continuous Hopfield fidelity.

Usage:
  python -X utf8 -u phase7_real_proofwriter.py
"""

from __future__ import annotations

import gc
import json
import re
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from phase4_horn_dag_ebm import HopfieldHornDAGPlanner, HornTask, _collate_horn_batch
from run_exp import RESULTS_DIR

DATA_PATH = RESULTS_DIR / "proofwriter_real_subset.json"
LLM_CACHE_PATH = RESULTS_DIR / "phase7_qwen15b_cache.json"
LLM_MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
EMB_MODEL_ID = "Qwen/Qwen3-Embedding-0.6B"


# ---------------------------------------------------------------------------
# Stage 1: System-1 LLM Baselines (Direct & CoT) + 1-Sentence Local Parser
# ---------------------------------------------------------------------------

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
5. If a sentence states multiple facts about one entity, output one FACT line per attribute.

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


def split_sentences(text: str) -> list[str]:
    parts = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s.strip()]
    return parts


def extract_tfu(raw: str) -> str:
    m = re.search(r"FINAL\s*:\s*(True|False|Unknown)", raw, flags=re.IGNORECASE)
    if m:
        return m.group(1).capitalize()
    matches = re.findall(r"\b(True|False|Unknown)\b", raw, flags=re.IGNORECASE)
    if matches:
        return matches[-1].capitalize()
    return "Unknown"


def run_batched_llm(
    mdl,
    tok,
    system_prompt: str,
    user_prompts: list[str],
    *,
    batch_size: int = 32,
    max_new_tokens: int = 64,
    label: str = "LLM",
) -> list[str]:
    t0 = time.perf_counter()
    outputs: list[str] = []
    for st in range(0, len(user_prompts), batch_size):
        sub = user_prompts[st : st + batch_size]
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
            gen_ids = mdl.generate(**inp, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=tok.pad_token_id)
        in_len = inp["input_ids"].shape[1]
        for row in gen_ids:
            outputs.append(tok.decode(row[in_len:], skip_special_tokens=True).strip())
        if (st // batch_size) % 4 == 0 or st + batch_size >= len(user_prompts):
            print(f"  [{label}] {min(st + batch_size, len(user_prompts)):4d}/{len(user_prompts)} ({time.perf_counter()-t0:.1f}s)")
    return outputs


def run_stage1_qwen(val_items: list[dict[str, Any]], test_items: list[dict[str, Any]]) -> dict[str, Any]:
    cache = json.loads(LLM_CACHE_PATH.read_text(encoding="utf-8")) if LLM_CACHE_PATH.exists() else {}
    if cache.get("parser_version") == "v2":
        print(f"================ STAGE 1: LOADING CACHED QWEN2.5-1.5B OUTPUTS ({LLM_CACHE_PATH.name}, v2) ================")
        return cache

    print(f"================ STAGE 1: RUNNING {LLM_MODEL_ID} (CACHED DIRECT/CoT + v2 1-SENTENCE PARSER) ================")
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(LLM_MODEL_ID, padding_side="left")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    mdl = AutoModelForCausalLM.from_pretrained(LLM_MODEL_ID, dtype=torch.bfloat16, device_map="cuda")
    mdl.eval()

    if "pred_direct" not in cache:
        test_q_prompts = [f"Theory: {x['theory']}\nQuestion: {x['question']}" for x in test_items]
        raw_direct = run_batched_llm(mdl, tok, SYS_DIRECT, test_q_prompts, batch_size=24, max_new_tokens=12, label="Direct")
        cache["raw_direct"] = raw_direct
        cache["pred_direct"] = [extract_tfu(r) for r in raw_direct]
    if "pred_cot" not in cache:
        test_q_prompts = [f"Theory: {x['theory']}\nQuestion: {x['question']}" for x in test_items]
        raw_cot = run_batched_llm(mdl, tok, SYS_COT, test_q_prompts, batch_size=16, max_new_tokens=240, label="CoT")
        cache["raw_cot"] = raw_cot
        cache["pred_cot"] = [extract_tfu(r) for r in raw_cot]

    # 1c. System-1 1-Sentence Local Parser across ALL unique sentences in val + test (ZERO multi-step chaining!)
    uniq_sents: list[str] = []
    seen_s: set[str] = set()
    for item in val_items + test_items:
        for s in split_sentences(item["theory"]) + [item["question"].strip()]:
            if s and s not in seen_s:
                seen_s.add(s)
                uniq_sents.append(s)
    print(f"  [Parser v2] Unique sentences across val+test: {len(uniq_sents)}")
    sent_prompts = [f"Sentence: {s}" for s in uniq_sents]
    parsed_outs = run_batched_llm(mdl, tok, SYS_SENT_PARSE, sent_prompts, batch_size=48, max_new_tokens=96, label="SentParseV2")
    cache["sent_parse_map"] = dict(zip(uniq_sents, parsed_outs))
    cache["parser_version"] = "v2"

    del mdl, tok
    gc.collect()
    torch.cuda.empty_cache()

    LLM_CACHE_PATH.write_text(json.dumps(cache, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"  [Saved] {LLM_CACHE_PATH} (v2)")
    return cache


# ---------------------------------------------------------------------------
# Stage 2: Clean Episode Grounding from 1-Sentence Parses (X -> Episode Entities)
# ---------------------------------------------------------------------------

Atom = tuple[str, str, int]  # (subj_norm, pred_norm, pol: 0=AFF, 1=NEG)


def _norm_txt(s: str) -> str:
    s = s.strip().lower()
    s = re.sub(r"[.!?,;]+$", "", s).strip()
    s = re.sub(r"\s+", " ", s)
    return s


def _parse_atom_str(chunk: str) -> Atom | None:
    parts = [p.strip() for p in chunk.split("|")]
    if len(parts) < 2:
        return None
    subj = _norm_txt(parts[0])
    pred = _norm_txt(parts[1])
    pol_s = parts[2].strip() if len(parts) >= 3 else "+"
    pol = 1 if ("-" in pol_s or "neg" in pol_s.lower() or "false" in pol_s.lower()) else 0
    # Strip any residual "not " / "does not " if 1.5B forgot to strip it — ALWAYS set pol=1 (NEVER double-flip 1->0!)
    if re.search(r"\b(is not|are not|does not|do not|cannot|not)\b", pred):
        pred = re.sub(r"\b(does not|do not)\s+", "", pred)
        pred = re.sub(r"\b(is|are)\s+not\b", r"\1", pred)
        pred = re.sub(r"\bnot\s+", "", pred).strip()
        pol = 1
    if not subj or not pred:
        return None
    return (subj, pred, pol)


def parse_sentence_output(raw: str) -> tuple[list[Atom], list[tuple[list[Atom], Atom]]]:
    facts: list[Atom] = []
    rules: list[tuple[list[Atom], Atom]] = []
    for line in raw.splitlines():
        line = line.strip()
        if not line:
            continue
        if "=>" in line:
            body = re.sub(r"^(RULE|FACT)\s*:\s*", "", line, flags=re.IGNORECASE).strip()
            lhs, rhs = body.split("=>", 1)
            prems = [a for a in (_parse_atom_str(p) for p in lhs.split(";")) if a is not None]
            concls = [a for a in (_parse_atom_str(c) for c in rhs.split(";")) if a is not None]
            if prems and concls:
                for c in concls:
                    rules.append((prems, c))
        elif "|" in line:
            body = re.sub(r"^(FACT|RULE|QUERY)\s*:\s*", "", line, flags=re.IGNORECASE).strip()
            for part in body.split(";"):
                a = _parse_atom_str(part)
                if a is not None:
                    facts.append(a)
    return facts, rules


def build_grounded_episode(
    item: dict[str, Any],
    sent_parse_map: dict[str, str],
) -> dict[str, Any]:
    """
    Combines 1-sentence parses for an episode, instantiates universal variable `X` over
    the episode's entities, and binarizes any 3-premise rule `A ^ B ^ C => D` cleanly.
    """
    raw_facts: list[Atom] = []
    raw_rules: list[tuple[list[Atom], Atom]] = []
    for s in split_sentences(item["theory"]):
        f_list, r_list = parse_sentence_output(sent_parse_map.get(s, ""))
        raw_facts.extend(f_list)
        raw_rules.extend(r_list)

    q_facts, _ = parse_sentence_output(sent_parse_map.get(item["question"].strip(), ""))
    if q_facts:
        q_atom = q_facts[0]
    else:
        q_atom = ("unknown", _norm_txt(item["question"]), 0)
    neg_q_atom: Atom = (q_atom[0], q_atom[1], 1 - q_atom[2])

    # Collect concrete episode entities (excluding variable 'x')
    entities: set[str] = set()
    for a in raw_facts + [q_atom]:
        if a[0] not in ("x", "someone", "something", "it", "they"):
            entities.add(a[0])
    for prems, concl in raw_rules:
        for a in prems + [concl]:
            if a[0] not in ("x", "someone", "something", "it", "they"):
                entities.add(a[0])
    if not entities:
        entities.add(q_atom[0])
    ent_list = sorted(entities)[:10]

    def _subst(a: Atom, ent: str) -> Atom:
        s = ent if a[0] in ("x", "someone", "something", "it", "they") else a[0]
        return (s, a[1], a[2])

    # Ground universal rules & binarize >=3-premise rules into Horn triples (p1, p2 -> c)
    TRUE_ATOM: Atom = ("__true__", "__always__", 0)
    axioms: list[Atom] = [TRUE_ATOM] + list(dict.fromkeys(raw_facts))
    grounded_rules: list[tuple[Atom, Atom, Atom]] = []
    seen_r: set[tuple[Atom, Atom, Atom]] = set()
    tmp_id = 0

    def _add_triple(p: Atom, q: Atom, c: Atom) -> None:
        if p == c or q == c or p == q:
            return
        key = (p, q, c) if p <= q else (q, p, c)
        if key not in seen_r:
            seen_r.add(key)
            grounded_rules.append((p, q, c))

    for prems, concl in raw_rules:
        has_var = any(a[0] in ("x", "someone", "something", "it", "they") for a in prems + [concl])
        inst_ents = ent_list if has_var else [ent_list[0]]
        for e in inst_ents:
            gp = [_subst(a, e) for a in prems]
            gc = _subst(concl, e)
            if len(gp) == 1:
                _add_triple(gp[0], TRUE_ATOM, gc)
            elif len(gp) == 2:
                _add_triple(gp[0], gp[1], gc)
            else:
                cur = gp[0]
                for idx_p in range(1, len(gp) - 1):
                    tmp_id += 1
                    nxt: Atom = (e, f"__conj_{tmp_id}__", 0)
                    _add_triple(cur, gp[idx_p], nxt)
                    cur = nxt
                _add_triple(cur, gp[-1], gc)

    return {
        "axioms": axioms,
        "rules": grounded_rules,
        "q_atom": q_atom,
        "neg_q_atom": neg_q_atom,
        "true_atom": TRUE_ATOM,
        "answer": item["answer"],
        "QDep": item["QDep"],
        "config": item["config"],
        "theory": item["theory"],
        "question": item["question"],
    }


def symbolic_oracle_tfu(ep: dict[str, Any], max_depth: int = 6) -> str:
    """Diagnostic upper-bound ceiling on the EXACT SAME System-1 parse (separates parse vs System-2 errors!)."""
    known = set(ep["axioms"])
    rules = ep["rules"]
    for _ in range(max_depth):
        added = False
        for p, q, c in rules:
            if p in known and q in known and c not in known:
                known.add(c)
                added = True
        if not added:
            break
    has_q = ep["q_atom"] in known
    has_nq = ep["neg_q_atom"] in known
    if has_q and not has_nq:
        return "True"
    if has_nq and not has_q:
        return "False"
    if has_q and has_nq:
        return "True"
    return "Unknown"


# ---------------------------------------------------------------------------
# Stage 3: Pretrained Qwen3-Embedding-0.6B + Episodic Hopfield Cleanup + FHRR
# ---------------------------------------------------------------------------

def embed_all_strings_qwen3(episodes: list[dict[str, Any]]) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    """
    Embeds every unique entity, predicate, AND full raw proposition sentence with locally
    cached `Qwen/Qwen3-Embedding-0.6B` (BF16, ~1.2 GB VRAM), then unloads cleanly!
    """
    print(f"\n================ STAGE 2: EMBEDDING WITH LOCALLY CACHED {EMB_MODEL_ID} ================")
    from transformers import AutoModel, AutoTokenizer

    uniq_parts: set[str] = set()
    uniq_full: set[str] = set()

    def _atom_sentence(a: Atom) -> str:
        if a[0] == "__true__":
            return "always true"
        return f"It is false that {a[0]} {a[1]}." if a[2] == 1 else f"{a[0]} {a[1]}."

    for ep in episodes:
        atoms = list(ep["axioms"]) + [ep["q_atom"], ep["neg_q_atom"]]
        for p, q, c in ep["rules"]:
            atoms.extend([p, q, c])
        for a in atoms:
            uniq_parts.add(a[0])
            uniq_parts.add(a[1])
            uniq_full.add(_atom_sentence(a))

    all_strs = sorted(uniq_parts | uniq_full)
    print(f"  [Qwen3-Emb] Unique strings (entities + predicates + full sentences): {len(all_strs)}")

    tok = AutoTokenizer.from_pretrained(EMB_MODEL_ID, padding_side="left")
    mdl = AutoModel.from_pretrained(EMB_MODEL_ID, dtype=torch.bfloat16, device_map="cuda")
    mdl.eval()

    vecs: dict[str, torch.Tensor] = {}
    t0 = time.perf_counter()
    bs = 128
    for st in range(0, len(all_strs), bs):
        sub = all_strs[st : st + bs]
        inp = tok(sub, return_tensors="pt", padding=True, truncation=True, max_length=64).to("cuda")
        with torch.no_grad():
            h = mdl(**inp).last_hidden_state
            # Last-token pooling (official Qwen3-Embedding pooling!)
            v = F.normalize(h[:, -1, :].float(), dim=-1).cpu()
        for s, vi in zip(sub, v):
            vecs[s] = vi
    print(f"  [Qwen3-Emb] Embedded {len(all_strs)} strings in {time.perf_counter()-t0:.1f}s (dim={next(iter(vecs.values())).numel()})")

    del mdl, tok
    gc.collect()
    torch.cuda.empty_cache()

    part_vecs = {s: vecs[s] for s in uniq_parts}
    full_vecs = {s: vecs[s] for s in uniq_full}
    return part_vecs, full_vecs


class FHRRProofProjector:
    """
    Pure-tensor Bochner / FHRR Phase-Binding + 1-Step Episodic Hopfield Cleanup over
    pretrained `Qwen3-Embedding-0.6B` entity & predicate vectors (`0` learned params!).
    """

    def __init__(self, d_emb: int = 1024, d_freq: int = 128, seed: int = 7070, device: str = "cuda"):
        g = torch.Generator().manual_seed(seed)
        self.d_freq = int(d_freq)
        self.device = device
        # Bochner Fourier projections: sigma=1.65 -> cos(P, NOT P) ~ 0.06, cos(swap) ~ 0.004!
        self.w_subj = (torch.randn(d_freq, d_emb, generator=g) * 1.65).to(device)
        self.w_pred = (torch.randn(d_freq, d_emb, generator=g) * 1.65).to(device)
        q_pol, _ = torch.linalg.qr(torch.randn(64, 2, generator=g))
        self.pol_basis = q_pol.T.contiguous().to(device)  # (2, 64)
        self.w_pol = (torch.randn(d_freq, 64, generator=g) * 2.0).to(device)

    @torch.no_grad()
    def _cleanup(self, v: torch.Tensor, mem: torch.Tensor, beta: float = 20.0) -> torch.Tensor:
        w = F.softmax(float(beta) * (v @ mem.T), dim=-1)
        return F.normalize(w @ mem, dim=-1)

    @torch.no_grad()
    def encode_episode_atoms(
        self,
        atoms: list[Atom],
        part_vecs: dict[str, torch.Tensor],
        full_vecs: dict[str, torch.Tensor],
        *,
        mode: str,  # "raw_qwen3" or "cleanup_fhrr"
    ) -> torch.Tensor:
        if mode == "raw_qwen3":
            def _s(a: Atom) -> str:
                return "always true" if a[0] == "__true__" else (f"It is false that {a[0]} {a[1]}." if a[2] == 1 else f"{a[0]} {a[1]}.")
            return torch.stack([full_vecs[_s(a)] for a in atoms], dim=0).to(self.device)

        # Collect episode-local entity & predicate Hopfield cleanup banks
        e_sub = torch.stack([part_vecs[a[0]] for a in atoms], dim=0).to(self.device)
        e_prd = torch.stack([part_vecs[a[1]] for a in atoms], dim=0).to(self.device)
        pol_i = torch.tensor([a[2] for a in atoms], device=self.device, dtype=torch.long)

        # 1-Step Episodic Hopfield Cleanup over episode entities & predicates (snaps "bear" <-> "the bear", "chase" <-> "chases"!)
        # Build unique memory bank of episode strings so identical strings don't over-weight by frequency
        u_sub = torch.stack([part_vecs[s] for s in sorted({a[0] for a in atoms})], dim=0).to(self.device)
        u_prd = torch.stack([part_vecs[p] for p in sorted({a[1] for a in atoms})], dim=0).to(self.device)
        e_sub = self._cleanup(e_sub, u_sub, beta=24.0)
        e_prd = self._cleanup(e_prd, u_prd, beta=24.0)
        f_pol = self.pol_basis[pol_i]

        theta = (
            torch.matmul(e_sub, self.w_subj.T)
            + torch.matmul(e_prd, self.w_pred.T)
            + torch.matmul(f_pol, self.w_pol.T)
        )
        return torch.cat([torch.cos(theta), torch.sin(theta)], dim=-1) / (self.d_freq ** 0.5)


# ---------------------------------------------------------------------------
# Stage 4: Continuous Hopfield-IRED System-2 Solver (`True / False / Unknown`)
# ---------------------------------------------------------------------------

def score_episodes_batched_hopfield(
    episodes: list[dict[str, Any]],
    planner: HopfieldHornDAGPlanner,
    proj: FHRRProofProjector,
    part_vecs: dict[str, torch.Tensor],
    full_vecs: dict[str, torch.Tensor],
    *,
    mode: str,
    max_depth: int = 4,
    n_gd: int = 50,
    n_restarts: int = 24,
    batch_size: int = 16,
) -> list[tuple[float, float, int, int]]:
    """
    GPU-batched Continuous Hopfield-IRED System-2 over real ProofWriter episodes (`0` BFS, `0` Prolog!).
    Evaluates BOTH `Q` and `NOT Q` across depths `S in {0, 1, ..., max_depth}` in parallel batches!
    """
    n_ep = len(episodes)
    # Pre-encode every episode's atom bank & pad into per-batch `(A, P, Q, C, zg)` tensors
    ep_data: list[dict[str, Any]] = []
    for ep in episodes:
        all_atoms: list[Atom] = list(ep["axioms"]) + [ep["q_atom"], ep["neg_q_atom"]]
        for p, q, c in ep["rules"]:
            all_atoms.extend([p, q, c])
        uniq_atoms = list(dict.fromkeys(all_atoms))
        a2i = {a: i for i, a in enumerate(uniq_atoms)}
        Z = proj.encode_episode_atoms(uniq_atoms, part_vecs, full_vecs, mode=mode)
        ax_ids = [a2i[a] for a in ep["axioms"]]
        r_ids = [(a2i[p], a2i[q], a2i[c]) for p, q, c in ep["rules"]]
        ep_data.append({"Z": Z, "ax": ax_ids, "rules": r_ids, "q": a2i[ep["q_atom"]], "nq": a2i[ep["neg_q_atom"]]})

    # Initialize with Depth S = 0 continuous cosine against episode axioms
    best_e = np.zeros((n_ep, 2), dtype=np.float64)
    best_obj = np.zeros((n_ep, 2), dtype=np.float64)
    best_s = np.zeros((n_ep, 2), dtype=np.int64)
    need_search: list[tuple[int, int]] = []

    for i, ed in enumerate(ep_data):
        Z = ed["Z"]
        z_ax = Z[ed["ax"]]
        for slot, gid in enumerate((ed["q"], ed["nq"])):
            mc = float((Z[gid : gid + 1] @ z_ax.T).max().item())
            e0 = -9.95 * mc
            best_e[i, slot] = e0
            best_obj[i, slot] = e0
            best_s[i, slot] = 0
            if mc < 0.96 and len(ed["rules"]) > 0:
                need_search.append((i, slot))

    # Run continuous Riemannian GD in GPU batches across depths S = 1 .. max_depth!
    dev = proj.device
    for S in range(1, max_depth + 1):
        # Skip queries already solved at lower depth (energy <= -9.65)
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
                ax = ed["ax"]
                A[bi, : len(ax)] = Z[ax]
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
                obj = e_step + 0.03 * float(S)
                if obj < best_obj[i, slot]:
                    best_obj[i, slot] = obj
                    best_e[i, slot] = e_step
                    best_s[i, slot] = S

    return [(float(best_e[i, 0]), float(best_e[i, 1]), int(best_s[i, 0]), int(best_s[i, 1])) for i in range(n_ep)]


def decide_tfu(eq: float, enq: float, tau: float) -> str:
    if eq <= tau and eq <= enq:
        return "True"
    if enq <= tau and enq < eq:
        return "False"
    return "Unknown"


def calibrate_tfu_tau(val_scores: list[tuple[float, float, str]], min_unk_recall: float = 0.90) -> float:
    """
    Strictly val-only Neyman-Pearson calibration: maximizes 3-class val accuracy subject to
    honest UNPROVABLE refusal (`val Unknown recall >= 90%`), preventing degenerate `Unknown = 0%`
    collapse when noisy prose parses lower true-proof recall on val!
    """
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


def evaluate_predictions(name: str, preds: list[str], items: list[dict[str, Any]]) -> dict[str, Any]:
    y_true = [x["answer"] for x in items]
    overall = round(float(np.mean([p == y for p, y in zip(preds, y_true)]) * 100.0), 1)
    by_ans = {
        a: round(float(np.mean([p == y for p, y in zip(preds, y_true) if y == a]) * 100.0), 1)
        for a in ("True", "False", "Unknown")
    }
    by_dep = {
        f"D{d}": round(float(np.mean([p == x["answer"] for p, x in zip(preds, items) if x["QDep"] == d]) * 100.0), 1)
        for d in (0, 1, 2, 3, 5)
    }
    by_dom: dict[str, float] = {}
    for dom_lbl, cfgs in (("Standard", {"depth-0"}), ("BirdsElec_OOD", {"birds-electricity"}), ("NatLang_Prose", {"NatLang", "depth-3ext-NatLang"})):
        sub = [(p, x["answer"]) for p, x in zip(preds, items) if x["config"] in cfgs]
        if sub:
            by_dom[dom_lbl] = round(float(np.mean([p == y for p, y in sub]) * 100.0), 1)
    print(f"  [{name:42s}] Overall={overall:5.1f}% | ByAns={by_ans} | ByDepth={by_dep}")
    print(f"      ByDomain={by_dom}")
    return {"overall_pct": overall, "by_answer": by_ans, "by_depth": by_dep, "by_domain": by_dom}


def main() -> None:
    t_all = time.perf_counter()
    data = json.loads(DATA_PATH.read_text(encoding="utf-8"))
    val_items, test_items = data["val"], data["test"]
    print(f"[DATA] Loaded REAL tasksource/proofwriter subset: val={len(val_items)}, test={len(test_items)}")

    # Stage 1: Qwen2.5-1.5B-Instruct (Direct, CoT, and 1-sentence local parser)
    llm_cache = run_stage1_qwen(val_items, test_items)
    sent_map = llm_cache["sent_parse_map"]

    val_eps = [build_grounded_episode(x, sent_map) for x in val_items]
    test_eps = [build_grounded_episode(x, sent_map) for x in test_items]

    # Stage 2: Embed all unique strings with locally cached Qwen3-Embedding-0.6B
    part_vecs, full_vecs = embed_all_strings_qwen3(val_eps + test_eps)
    proj = FHRRProofProjector(d_emb=next(iter(part_vecs.values())).numel(), d_freq=128, seed=7070, device="cuda")

    # Measure & print raw Qwen3-Emb cos(Q, NOT Q) vs FHRR cos(Q, NOT Q)!
    raw_neg_cos, fhrr_neg_cos = [], []
    for ep in test_eps:
        pair = [ep["q_atom"], ep["neg_q_atom"]]
        zr = proj.encode_episode_atoms(pair, part_vecs, full_vecs, mode="raw_qwen3")
        zf = proj.encode_episode_atoms(pair, part_vecs, full_vecs, mode="cleanup_fhrr")
        raw_neg_cos.append(float((zr[0] * zr[1]).sum().item()))
        fhrr_neg_cos.append(float((zf[0] * zf[1]).sum().item()))
    print(
        f"  [Negation Geometry on 116 Real ProofWriter Queries] "
        f"Raw Qwen3-Emb cos(Q, NOT Q) = {np.mean(raw_neg_cos):.3f} | "
        f"Cleanup + FHRR cos(Q, NOT Q) = {np.mean(fhrr_neg_cos):.3f}"
    )

    # Stage 3: Continuous Hopfield-IRED System-2 (Raw Qwen3-Emb vs Cleanup + FHRR!)
    print("\n================ STAGE 3: CONTINUOUS HOPFIELD-IRED SYSTEM-2 ON REAL PROOFWRITER ================")
    pl = HopfieldHornDAGPlanner(beta_start=4.0, beta_end=4.0, use_pairwise_bridge=True)

    sys2_preds: dict[str, list[str]] = {}
    sys2_meta: dict[str, Any] = {}
    for mode, label in (
        ("raw_qwen3", "Sys1 + Raw Qwen3-Emb -> Hopfield Sys2"),
        ("cleanup_fhrr", "Sys1 + Cleanup + FHRR -> Hopfield Sys2"),
    ):
        t_m = time.perf_counter()
        val_raw = score_episodes_batched_hopfield(val_eps, pl, proj, part_vecs, full_vecs, mode=mode, max_depth=5, n_gd=55, n_restarts=24, batch_size=16)
        val_sc = [(eq, enq, ep["answer"]) for (eq, enq, _, _), ep in zip(val_raw, val_eps)]
        tau = calibrate_tfu_tau(val_sc)
        val_acc = round(float(np.mean([decide_tfu(eq, enq, tau) == y for eq, enq, y in val_sc]) * 100.0), 1)

        tst_raw = score_episodes_batched_hopfield(test_eps, pl, proj, part_vecs, full_vecs, mode=mode, max_depth=5, n_gd=55, n_restarts=24, batch_size=16)
        t_preds = [decide_tfu(eq, enq, tau) for eq, enq, _, _ in tst_raw]
        sys2_preds[label] = t_preds
        sys2_meta[label] = {"tau": round(tau, 3), "val_acc_pct": val_acc, "elapsed_s": round(time.perf_counter() - t_m, 1)}
        print(f"  [{label}] calibrated val tau={tau:.3f} (val_acc={val_acc:.1f}%) | test done in {time.perf_counter()-t_m:.1f}s")

    # Stage 4: Full Head-to-Head Results Table!
    print("\n================ STAGE 4: HEAD-TO-HEAD RESULTS ON REAL PROOFWRITER (n = 116) ================")
    oracle_preds = [symbolic_oracle_tfu(ep, max_depth=6) for ep in test_eps]
    summary = {
        "1_Qwen2.5-1.5B_Direct": evaluate_predictions("1. Qwen2.5-1.5B-Instruct (Direct)", llm_cache["pred_direct"], test_items),
        "2_Qwen2.5-1.5B_CoT": evaluate_predictions("2. Qwen2.5-1.5B-Instruct (CoT)", llm_cache["pred_cot"], test_items),
        "3_Sys1_RawQwen3_Hopfield": evaluate_predictions("3. Sys1 + Raw Qwen3 -> Hopfield Sys2", sys2_preds["Sys1 + Raw Qwen3-Emb -> Hopfield Sys2"], test_items),
        "4_Sys1_CleanupFHRR_Hopfield": evaluate_predictions("4. Sys1 + Cleanup+FHRR -> Hopfield (OURS)", sys2_preds["Sys1 + Cleanup + FHRR -> Hopfield Sys2"], test_items),
        "5_Oracle_SameParse_Symbolic": evaluate_predictions("5. [Ceiling] Same Sys1 Parse -> Symbolic", oracle_preds, test_items),
    }

    # Exact agreement between our Continuous Hopfield System-2 and Symbolic Ceiling on the same parse!
    agree_sym = round(float(np.mean([p == o for p, o in zip(sys2_preds["Sys1 + Cleanup + FHRR -> Hopfield Sys2"], oracle_preds)]) * 100.0), 1)
    print(f"\n  [System-2 Continuous Fidelity vs Symbolic Ceiling on SAME Parse] Agreement = {agree_sym:.1f}%")

    p_out = RESULTS_DIR / "phase7_real_proofwriter_results.json"
    p_out.write_text(
        json.dumps(
            {
                "dataset": "tasksource/proofwriter (real OWA subset: val=45, test=116)",
                "negation_geometry": {
                    "raw_qwen3_cos_q_notq": round(float(np.mean(raw_neg_cos)), 4),
                    "cleanup_fhrr_cos_q_notq": round(float(np.mean(fhrr_neg_cos)), 4),
                },
                "sys2_meta": sys2_meta,
                "sys2_vs_symbolic_agreement_pct": agree_sym,
                "results": summary,
                "elapsed_s": round(time.perf_counter() - t_all, 1),
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(f"\n[DONE] Saved {p_out} ({time.perf_counter() - t_all:.1f}s)")


if __name__ == "__main__":
    main()
