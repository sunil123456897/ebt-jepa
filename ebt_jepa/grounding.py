"""
Canonical Atom/Rule Grounding & Verification (`ebt_jepa/grounding.py`):
  - Parses compact `FACT:` / `RULE:` lines (`subj | pred | +/-` and `P1 ; P2 => C`)
  - Grounds universal variable `X` over the episode's entities
  - Binarizes >=3-premise conjunctions into Horn triples `(P, Q -> C)`
  - Provides an independent symbolic forward-chaining verifier for testing & ceiling checks.
"""

from __future__ import annotations

import re
from typing import Any

Atom = tuple[str, str, int]  # (subject_norm, predicate_norm, polarity: 0=AFF, 1=NEG)
TRUE_ATOM: Atom = ("__true__", "__always__", 0)


def normalize_text(s: str) -> str:
    s = s.strip().lower()
    s = re.sub(r"[.!?,;]+$", "", s).strip()
    return re.sub(r"\s+", " ", s)


def split_sentences(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s.strip()]


def parse_atom(chunk: str) -> Atom | None:
    parts = [p.strip() for p in chunk.split("|")]
    if len(parts) < 2:
        return None
    subj = normalize_text(parts[0])
    pred = normalize_text(parts[1])
    pol_s = parts[2].strip() if len(parts) >= 3 else "+"
    pol = 1 if ("-" in pol_s or "neg" in pol_s.lower() or "false" in pol_s.lower()) else 0
    if re.search(r"\b(is not|are not|does not|do not|cannot|not)\b", pred):
        pred = re.sub(r"\b(does not|do not)\s+", "", pred)
        pred = re.sub(r"\b(is|are)\s+not\b", r"\1", pred)
        pred = re.sub(r"\bnot\s+", "", pred).strip()
        pol = 1
    if not subj or not pred:
        return None
    return (subj, pred, pol)


def parse_canonical_lines(raw: str) -> tuple[list[Atom], list[tuple[list[Atom], Atom]]]:
    facts: list[Atom] = []
    rules: list[tuple[list[Atom], Atom]] = []
    for line in raw.splitlines():
        line = line.strip()
        if not line:
            continue
        if "=>" in line:
            body = re.sub(r"^(RULE|FACT)\s*:\s*", "", line, flags=re.IGNORECASE).strip()
            lhs, rhs = body.split("=>", 1)
            prems = [a for a in (parse_atom(p) for p in lhs.split(";")) if a is not None]
            concls = [a for a in (parse_atom(c) for c in rhs.split(";")) if a is not None]
            if prems and concls:
                for c in concls:
                    rules.append((prems, c))
        elif "|" in line:
            body = re.sub(r"^(FACT|RULE|QUERY)\s*:\s*", "", line, flags=re.IGNORECASE).strip()
            for part in body.split(";"):
                a = parse_atom(part)
                if a is not None:
                    facts.append(a)
    return facts, rules


def parse_query_spec(raw: str) -> tuple[list[Atom], Atom] | None:
    """
    Parses a canonical query line into `(query_premises, goal_atom)`.
      - Atomic query (`QUERY: A | p | +` or `FACT: A | p | +`) -> `([], goal_atom)`
      - Implicative query (`RULE: P1 ; P2 => Q`) -> `([P1, P2], Q)` via the Deduction Theorem.
    """
    facts, rules = parse_canonical_lines(raw)
    if facts:
        return [], facts[0]
    if rules:
        prems, concl = rules[0]
        return list(prems), concl
    return None


def format_atom(a: Atom) -> str:
    if a == TRUE_ATOM:
        return "TRUE"
    return f"NOT({a[0]} {a[1]})" if a[2] == 1 else f"{a[0]} {a[1]}"


def ground_episode(
    raw_facts: list[Atom],
    raw_rules: list[tuple[list[Atom], Atom]],
    q_atom: Atom,
    *,
    query_prems: list[Atom] | None = None,
    forbidden: list[Atom] | None = None,
) -> dict[str, Any]:
    """Instantiates `X`-rules over episode entities and binarizes >=3-premise rules into Horn triples."""
    neg_q_atom: Atom = (q_atom[0], q_atom[1], 1 - q_atom[2])
    q_prems = list(dict.fromkeys(query_prems or []))
    var_tokens = {"x", "someone", "something", "it", "they"}

    entities: set[str] = set()
    for a in raw_facts + q_prems + [q_atom] + list(forbidden or []):
        if a[0] not in var_tokens:
            entities.add(a[0])
    for prems, concl in raw_rules:
        for a in prems + [concl]:
            if a[0] not in var_tokens:
                entities.add(a[0])
    if not entities:
        entities.add(q_atom[0])
    ent_list = sorted(entities)[:12]

    def _subst(a: Atom, ent: str) -> Atom:
        return (ent if a[0] in var_tokens else a[0], a[1], a[2])

    axioms: list[Atom] = [TRUE_ATOM] + list(dict.fromkeys(raw_facts))
    grounded_rules: list[tuple[Atom, Atom, Atom]] = []
    seen_r: set[tuple[Atom, Atom, Atom]] = set()
    tmp_id = 0

    def _add(p: Atom, q: Atom, c: Atom) -> None:
        if p == c or q == c or p == q:
            return
        key = (p, q, c) if p <= q else (q, p, c)
        if key not in seen_r:
            seen_r.add(key)
            grounded_rules.append((p, q, c))

    for prems, concl in raw_rules:
        has_var = any(a[0] in var_tokens for a in prems + [concl])
        inst_ents = ent_list if has_var else [ent_list[0]]
        for e in inst_ents:
            gp = [_subst(a, e) for a in prems]
            gc = _subst(concl, e)
            if len(gp) == 1:
                _add(gp[0], TRUE_ATOM, gc)
            elif len(gp) == 2:
                _add(gp[0], gp[1], gc)
            else:
                cur = gp[0]
                for idx_p in range(1, len(gp) - 1):
                    tmp_id += 1
                    nxt: Atom = (e, f"__conj_{tmp_id}__", 0)
                    _add(cur, gp[idx_p], nxt)
                    cur = nxt
                _add(cur, gp[-1], gc)

    return {
        "axioms": axioms,
        "rules": grounded_rules,
        "q_atom": q_atom,
        "neg_q_atom": neg_q_atom,
        "query_prems": q_prems,
        "forbidden": list(forbidden or []),
    }


def _forward_chain_closure(
    axioms: list[Atom],
    rules: list[tuple[Atom, Atom, Atom]],
    forb: set[Atom],
    max_depth: int,
) -> set[Atom]:
    known = set(axioms) - forb
    for _ in range(max_depth):
        added = False
        for p, q, c in rules:
            if p in known and q in known and c not in forb and c not in known:
                known.add(c)
                added = True
        if not added:
            break
    return known


def verify_symbolic_tfu(episode: dict[str, Any], max_depth: int = 8) -> str:
    """Independent forward-chaining symbolic verifier for tests and upper-bound diagnostics."""
    forb = set(episode.get("forbidden", []))
    rules = episode["rules"]
    q_prems: list[Atom] = list(episode.get("query_prems") or [])

    if not q_prems:
        known = _forward_chain_closure(episode["axioms"], rules, forb, max_depth)
        has_q = episode["q_atom"] in known
        has_nq = episode["neg_q_atom"] in known
        if has_q and not has_nq:
            return "True"
        if has_nq and not has_q:
            return "False"
        if has_q and has_nq:
            return "True"
        return "Unknown"

    # Implicative query `P1 ^ ... ^ Pk => Q`:
    #   True  iff T U {P1..Pk} |- Q (Deduction Theorem)
    #   False iff T |- P1, ..., T |- Pk AND T |- NOT Q  (sound refutation: T |- P ^ NOT Q)
    known_plus = _forward_chain_closure(list(episode["axioms"]) + q_prems, rules, forb, max_depth)
    if episode["q_atom"] in known_plus:
        return "True"
    known_base = _forward_chain_closure(episode["axioms"], rules, forb, max_depth)
    if all(p in known_base for p in q_prems) and episode["neg_q_atom"] in known_base:
        return "False"
    return "Unknown"
