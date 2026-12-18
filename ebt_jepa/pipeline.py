"""
End-to-End Soft VSA / Bochner-FHRR Neuro-Symbolic Reasoner (`ebt_jepa/pipeline.py`):
  `System-1 (Canonical Rules OR Pretrained Qwen2.5 Local Parser)`
    -> `Slot Encoder (Zero-Weight ByteJL OR Pretrained Qwen3-Embedding-0.6B)`
    -> `1-Step Episodic Hopfield Cleanup + Bochner/FHRR Phase-Binding`
    -> `Soft VSA Cosine Forward-Chaining System-2 (default, <2 ms/task, full DAG proof trace)`
       or optional `Hopfield-IRED GD` backend (`backend="hopfield_gd"` for ablations).
"""

from __future__ import annotations

import re
from typing import Any

import torch

from .fhrr import FHRRAtomProjector, IntraWordByteJL
from .grounding import (
    Atom,
    format_atom,
    ground_episode,
    parse_canonical_lines,
    parse_query_spec,
    split_sentences,
)
from .hopfield_dag import (
    HopfieldHornDAGPlanner,
    HornProblem,
    solve_single_goal_auto_depth,
    solve_single_goal_cosine_fc,
)


SYS_SENT_PARSE = """Convert ONE English sentence into simple atomic FACT(s) or RULE(s).
Format strictly (1 item per line, no extra commentary):
- For facts:  FACT: <Subject> | <positive predicate> | <+ or ->
- For rules:  RULE: <P1_subj> | <P1_pred> | <+|-> [; <P2_subj> | <P2_pred> | <+|->] => <C_subj> | <C_pred> | <+|->

Strict Rules:
1. Predicate MUST be short, canonical, and POSITIVE (remove "not", "does not", "do not", "is very", "seems to be"). NEVER invent antonyms (for "is not complete" write "is complete | -").
2. Put "-" for negated statements and "+" for positive statements.
3. KEEP exact concrete subjects ("the circuit", "the switch", "the dog", "the bear", "Gary"). NEVER replace a named entity with X!
4. Use variable X ONLY for universal rules ("All ...", "If someone/something ...", "Anyone ...", "People who ...").
5. If one sentence states multiple facts about one entity, output one FACT line per attribute.

Examples:
Sentence: The dog visits the bear.
FACT: the dog | visits the bear | +

Sentence: The circuit is not complete.
FACT: the circuit | is complete | -

Sentence: If the circuit has the switch and the switch is on then the circuit is complete.
RULE: the circuit | has the switch | + ; the switch | is on | + => the circuit | is complete | +

Sentence: Round, cold people are blue.
RULE: X | is round | + ; X | is cold | + => X | is blue | +

Sentence: All quiet things are kind.
RULE: X | is quiet | + => X | is kind | +"""


def _hf_dtype_kwargs(dtype: torch.dtype) -> dict[str, torch.dtype]:
    """Return `dtype` for transformers>=4.56, or legacy `torch_dtype` for older versions."""
    try:
        import transformers

        parts = transformers.__version__.split(".")
        m_maj = re.match(r"(\d+)", parts[0]) if len(parts) > 0 else None
        m_min = re.match(r"(\d+)", parts[1]) if len(parts) > 1 else None
        if m_maj and m_min and (int(m_maj.group(1)), int(m_min.group(1))) >= (4, 56):
            return {"dtype": dtype}
    except ImportError:
        pass
    return {"torch_dtype": dtype}


class EBTJEPAReasoner:
    """
    Unified Soft VSA / Bochner-FHRR Neuro-Symbolic Reasoner (`True / False / Unknown`).

    Default (`embedder="byte_jl"`, `backend="cosine_fc"`) runs with ZERO external weights
    in <0.2s on CPU or CUDA with full traced Horn-DAG proofs.
    Pass `embedder="qwen3"` (and `solve_natural_language(...)`) for pretrained natural-language
    solving, or `backend="hopfield_gd"` for the legacy continuous Riemannian GD ablation.
    """

    def __init__(
        self,
        *,
        embedder: str = "byte_jl",   # "byte_jl" or "qwen3"
        backend: str = "cosine_fc",  # "cosine_fc" (default, <2ms) or "hopfield_gd" (legacy)
        tau: float = -9.55,
        cos_threshold: float = 0.88,
        max_waves: int = 8,
        max_depth: int = 2,
        n_commit_waves: int = 4,
        n_gd: int = 55,
        n_restarts: int = 24,
        device: str | None = None,
    ):
        if backend not in ("cosine_fc", "hopfield_gd"):
            raise ValueError(f"Unknown backend={backend!r}; expected 'cosine_fc' or 'hopfield_gd'")
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.embedder_kind = embedder
        self.backend = backend
        self.tau = float(tau)
        self.cos_threshold = float(cos_threshold)
        self.max_waves = int(max_waves)
        self.max_depth = int(max_depth)
        self.n_commit_waves = int(n_commit_waves)
        self.n_gd = int(n_gd)
        self.n_restarts = int(n_restarts)
        self.planner: HopfieldHornDAGPlanner | None = (
            HopfieldHornDAGPlanner(beta_start=4.0, beta_end=4.0, use_pairwise_bridge=True)
            if backend == "hopfield_gd"
            else None
        )

        self._qwen_emb = None
        self._qwen_tok = None
        if embedder == "byte_jl":
            self.byte_jl = IntraWordByteJL(d_out=128, seed=2026).to(self.device)
            self.fhrr = FHRRAtomProjector(d_emb=128, d_freq=128, seed=7070).to(self.device)
        elif embedder == "qwen3":
            self.byte_jl = None
            from transformers import AutoModel, AutoTokenizer

            is_cuda = torch.device(self.device).type == "cuda"
            self._qwen_tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-Embedding-0.6B", padding_side="left")
            self._qwen_emb = AutoModel.from_pretrained(
                "Qwen/Qwen3-Embedding-0.6B",
                device_map=self.device,
                **_hf_dtype_kwargs(torch.bfloat16 if is_cuda else torch.float32),
            )
            self._qwen_emb.eval()
            d_emb = int(self._qwen_emb.config.hidden_size)
            self.fhrr = FHRRAtomProjector(d_emb=d_emb, d_freq=128, seed=7070).to(self.device)
        else:
            raise ValueError(f"Unknown embedder={embedder!r}; expected 'byte_jl' or 'qwen3'")

    @torch.no_grad()
    def _embed_strings(self, strings: list[str]) -> dict[str, torch.Tensor]:
        uniq = sorted(set(strings))
        if self.embedder_kind == "byte_jl":
            assert self.byte_jl is not None
            vecs = self.byte_jl.encode_strings(uniq, device=self.device)
        else:
            assert self._qwen_tok is not None and self._qwen_emb is not None
            inp = self._qwen_tok(uniq, return_tensors="pt", padding=True, truncation=True, max_length=64).to(self.device)
            h = self._qwen_emb(**inp).last_hidden_state
            vecs = torch.nn.functional.normalize(h[:, -1, :].float(), dim=-1)
        return {s: vecs[i] for i, s in enumerate(uniq)}

    def _solve_goal(
        self,
        ax_ids: list[int],
        r_ids: list[tuple[int, int, int]],
        goal_id: int,
        f_ids: list[int],
        Z: torch.Tensor,
    ) -> dict[str, Any]:
        prob = HornProblem(axioms=ax_ids, rules=r_ids, goal=goal_id, forbidden=f_ids)
        if self.backend == "cosine_fc":
            return solve_single_goal_cosine_fc(
                prob,
                Z,
                max_waves=self.max_waves,
                cos_threshold=self.cos_threshold,
            )
        if self.planner is None:
            self.planner = HopfieldHornDAGPlanner(beta_start=4.0, beta_end=4.0, use_pairwise_bridge=True)
        return solve_single_goal_auto_depth(
            self.planner,
            prob,
            Z,
            max_depth=self.max_depth,
            n_commit_waves=self.n_commit_waves,
            n_gd=self.n_gd,
            n_restarts=self.n_restarts,
        )

    def solve_episode(self, episode: dict[str, Any]) -> dict[str, Any]:
        """Solves a grounded episode (atomic or implicative `P => Q`) via Cleanup + FHRR + System-2."""
        q_prems: list[Atom] = list(episode.get("query_prems") or [])
        all_atoms: list[Atom] = (
            list(episode["axioms"])
            + q_prems
            + [episode["q_atom"], episode["neg_q_atom"]]
            + list(episode.get("forbidden", []))
        )
        for p, q, c in episode["rules"]:
            all_atoms.extend([p, q, c])
        uniq_atoms = list(dict.fromkeys(all_atoms))
        a2i = {a: i for i, a in enumerate(uniq_atoms)}

        str_vecs = self._embed_strings([a[0] for a in uniq_atoms] + [a[1] for a in uniq_atoms])
        e_sub = torch.stack([str_vecs[a[0]] for a in uniq_atoms], dim=0)
        e_prd = torch.stack([str_vecs[a[1]] for a in uniq_atoms], dim=0)
        pol_i = torch.tensor([a[2] for a in uniq_atoms], device=self.device, dtype=torch.long)
        u_sub = torch.stack([str_vecs[s] for s in sorted({a[0] for a in uniq_atoms})], dim=0)
        u_prd = torch.stack([str_vecs[p] for p in sorted({a[1] for a in uniq_atoms})], dim=0)

        Z = self.fhrr.bind(e_sub, e_prd, pol_i, mem_subj=u_sub, mem_pred=u_prd, cleanup_beta=24.0)

        ax_ids = [a2i[a] for a in episode["axioms"]]
        r_ids = [(a2i[p], a2i[q], a2i[c]) for p, q, c in episode["rules"]]
        f_ids = [a2i[f] for f in episode.get("forbidden", [])]
        q_prem_ids = [a2i[p] for p in q_prems]

        if not q_prem_ids:
            res_q = self._solve_goal(ax_ids, r_ids, a2i[episode["q_atom"]], f_ids, Z)
            res_nq = self._solve_goal(ax_ids, r_ids, a2i[episode["neg_q_atom"]], f_ids, Z)
        else:
            # Deduction Theorem: T |- (P1 ^ ... ^ Pk => Q)  iff  T U {P1..Pk} |- Q
            ax_plus = list(dict.fromkeys(ax_ids + q_prem_ids))
            res_q = self._solve_goal(ax_plus, r_ids, a2i[episode["q_atom"]], f_ids, Z)
            # Sound refutation: T |- NOT(P => Q)  iff  T |- P1, ..., T |- Pk AND T |- NOT Q
            ref_parts = [self._solve_goal(ax_ids, r_ids, a2i[episode["neg_q_atom"]], f_ids, Z)]
            for pid in q_prem_ids:
                ref_parts.append(self._solve_goal(ax_ids, r_ids, pid, f_ids, Z))
            worst_e = max(r["energy_per_step"] for r in ref_parts)
            merged_steps: list[tuple[int, int, int]] = []
            seen_s: set[tuple[int, int, int]] = set()
            for r in ref_parts:
                for st in r["steps"]:
                    if st not in seen_s:
                        seen_s.add(st)
                        merged_steps.append(st)
            res_nq = {
                "energy_per_step": worst_e,
                "depth": max(r["depth"] for r in ref_parts),
                "commit_waves": max(r["commit_waves"] for r in ref_parts),
                "steps": merged_steps,
            }

        eq, enq = res_q["energy_per_step"], res_nq["energy_per_step"]
        contradiction = False
        # 1e-4 absorbs fp32 cosine jitter (~1.2e-6 per ULP at energy scale -10.0) on exact ties.
        if eq <= self.tau and enq <= self.tau and abs(eq - enq) <= 1e-4:
            verdict, win = "Unknown", res_q
            contradiction = True
        elif eq <= self.tau and eq <= enq:
            verdict, win = "True", res_q
        elif enq <= self.tau and enq < eq:
            verdict, win = "False", res_nq
        else:
            verdict, win = "Unknown", (res_q if eq <= enq else res_nq)

        proof_lines = (
            []
            if verdict == "Unknown"
            else [
                f"[{format_atom(uniq_atoms[x])}] ^ [{format_atom(uniq_atoms[y])}] -> [{format_atom(uniq_atoms[w])}]"
                for x, y, w in win["steps"]
            ]
        )
        return {
            "answer": verdict,
            "contradiction": contradiction,
            "backend": self.backend,
            "energy_q": round(eq, 3),
            "energy_not_q": round(enq, 3),
            "tau": self.tau,
            "selected_depth": win["depth"],
            "proof": proof_lines,
        }

    def solve_canonical(self, rules_and_facts: str, query_line: str, forbidden_lines: str = "") -> dict[str, Any]:
        raw_f, raw_r = parse_canonical_lines(rules_and_facts)
        q_spec = parse_query_spec(query_line)
        forb_f, _ = parse_canonical_lines(forbidden_lines) if forbidden_lines.strip() else ([], [])
        if q_spec is None:
            raise ValueError(f"Could not parse query line: {query_line!r}")
        q_prems, q_atom = q_spec
        ep = ground_episode(raw_f, raw_r, q_atom, query_prems=q_prems, forbidden=forb_f)
        return self.solve_episode(ep)

    def solve_natural_language(self, theory: str, question: str, *, parser_model: str = "Qwen/Qwen2.5-1.5B-Instruct") -> dict[str, Any]:
        """Parses free-form English with a local pretrained System-1 LLM, then solves via Soft VSA System-2."""
        from transformers import AutoModelForCausalLM, AutoTokenizer

        tok = AutoTokenizer.from_pretrained(parser_model, padding_side="left")
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        is_cuda = torch.device(self.device).type == "cuda"
        mdl = AutoModelForCausalLM.from_pretrained(
            parser_model,
            device_map=self.device,
            **_hf_dtype_kwargs(torch.bfloat16 if is_cuda else torch.float32),
        )
        mdl.eval()

        sents = split_sentences(theory) + [question.strip()]
        chats = [
            tok.apply_chat_template(
                [{"role": "system", "content": SYS_SENT_PARSE}, {"role": "user", "content": f"Sentence: {s}"}],
                tokenize=False,
                add_generation_prompt=True,
            )
            for s in sents
        ]
        inp = tok(chats, return_tensors="pt", padding=True, truncation=True, max_length=512).to(self.device)
        with torch.no_grad():
            gen = mdl.generate(**inp, max_new_tokens=96, do_sample=False, pad_token_id=tok.pad_token_id)
        in_len = inp["input_ids"].shape[1]
        parsed = [tok.decode(row[in_len:], skip_special_tokens=True).strip() for row in gen]
        del mdl, tok
        if is_cuda:
            torch.cuda.empty_cache()

        raw_f, raw_r = [], []
        for p_txt in parsed[:-1]:
            fl, rl = parse_canonical_lines(p_txt)
            raw_f.extend(fl)
            raw_r.extend(rl)
        q_spec = parse_query_spec(parsed[-1])
        if q_spec is None:
            raise ValueError(f"System-1 parser could not extract query atom/rule from: {parsed[-1]!r}")
        q_prems, q_atom = q_spec
        ep = ground_episode(raw_f, raw_r, q_atom, query_prems=q_prems)
        out = self.solve_episode(ep)
        out["parsed_lines"] = parsed
        return out
