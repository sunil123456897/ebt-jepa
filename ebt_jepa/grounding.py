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
        pred = re.sub(r"\bcannot\s+", "", pred)
        pred = re.sub(r"\b(is|are)\s+not\b", r"\1", pred)
        pred = re.sub(r"\bnot\s+", "", pred)
        pred = re.sub(r"\s+", " ", pred).strip()
        pol = 1 - pol
    if not subj or not pred:
        return None
    return (subj, pred, pol)


def parse_canonical_lines(raw: str) -> tuple[list[Atom], list[tuple[list[Atom], Atom]]]:
    facts, rules, _ = parse_canonical_logic(raw)
    return facts, rules


def parse_canonical_logic(raw: str) -> tuple[list[Atom], list[tuple[list[Atom], Atom]], list[list[Atom]]]:
    """
    Parses canonical `FACT:`, `RULE:`, and `DISJ:` (`A || B`) lines into:
      - `facts`: list[Atom]
      - `rules`: list[(premises, conclusion)]
      - `disjunctions`: list[list[Atom]] (2+ disjuncts separated by `||`)
    """
    facts: list[Atom] = []
    rules: list[tuple[list[Atom], Atom]] = []
    disjunctions: list[list[Atom]] = []
    for line in raw.splitlines():
        line = line.strip()
        if not line:
            continue
        # Strip optional bullet/numbering prefix like "- FACT:" or "1. RULE:"
        line = re.sub(r"^(?:[-*]|\d+[.)])\s+", "", line).strip()
        if "=>" in line:
            body = re.sub(r"^(RULE|FACT|DISJ|QUERY_RULE|QUERY)\s*:\s*", "", line, flags=re.IGNORECASE).strip()
            lhs, rhs = body.split("=>", 1)
            prems = [a for a in (parse_atom(p) for p in lhs.split(";")) if a is not None]
            if "||" in rhs:
                # Conditional disjunction `P1 ; P2 => A || B` encoded as contrapositive Horn rules
                # `P1 ; P2 ; NOT A => B` and `P1 ; P2 ; NOT B => A`
                disjs = [a for a in (parse_atom(c) for c in rhs.split("||")) if a is not None]
                if prems and len(disjs) == 2:
                    a0, a1 = disjs[0], disjs[1]
                    rules.append((prems + [(a0[0], a0[1], 1 - a0[2])], a1))
                    rules.append((prems + [(a1[0], a1[1], 1 - a1[2])], a0))
                elif prems and len(disjs) == 1:
                    rules.append((prems, disjs[0]))
            else:
                concls = [a for a in (parse_atom(c) for c in rhs.split(";")) if a is not None]
                if prems and concls:
                    for c in concls:
                        rules.append((prems, c))
        elif "||" in line:
            body = re.sub(r"^(DISJ|FACT|RULE|QUERY_OR|QUERY)\s*:\s*", "", line, flags=re.IGNORECASE).strip()
            disjs = [a for a in (parse_atom(p) for p in body.split("||")) if a is not None]
            if len(disjs) >= 2:
                disjunctions.append(disjs)
            elif len(disjs) == 1:
                facts.append(disjs[0])
        elif "|" in line:
            body = re.sub(r"^(FACT|RULE|QUERY|QUERY_AND|QUERY_EXISTS|EXISTS)\s*:\s*", "", line, flags=re.IGNORECASE).strip()
            for part in body.split(";"):
                a = parse_atom(part)
                if a is not None:
                    facts.append(a)
    return facts, rules, disjunctions


def parse_query_spec_v2(raw: str) -> dict[str, Any] | None:
    """
    Rich query parser supporting:
      - `QUERY: A` -> `{"kind": "atom", "atoms": [A]}`
      - `QUERY_AND: A ; B` -> `{"kind": "and", "atoms": [A, B]}`
      - `QUERY_OR: A || B` -> `{"kind": "or", "atoms": [A, B]}`
      - `QUERY_RULE: P1 ; P2 => Q` -> `{"kind": "implies", "prems": [P1, P2], "concl": Q}`
      - `QUERY_EXISTS: X | p1 | + ; X | p2 | +` -> `{"kind": "exists", "atoms": [A1, A2]}`
    """
    for line in raw.splitlines():
        s = re.sub(r"^(?:[-*]|\d+[.)])\s+", "", line.strip()).strip()
        if not s:
            continue
        upper = s.upper()
        if upper.startswith("QUERY_EXISTS:") or upper.startswith("EXISTS:"):
            body = s.split(":", 1)[1].strip()
            atoms = [a for a in (parse_atom(p) for p in body.split(";")) if a is not None]
            if atoms:
                return {"kind": "exists", "atoms": atoms}
        if "=>" in s:
            _, rules, _ = parse_canonical_logic(s)
            if rules:
                prems, concl = rules[0]
                return {"kind": "implies", "prems": list(prems), "concl": concl}
        if "||" in s:
            _, _, disjs = parse_canonical_logic(s)
            if disjs:
                return {"kind": "or", "atoms": disjs[0]}
        if "|" in s:
            facts, _, _ = parse_canonical_logic(s)
            if len(facts) >= 2:
                if any(a[0] in {"x", "someone", "something"} for a in facts):
                    return {"kind": "exists", "atoms": facts}
                return {"kind": "and", "atoms": facts}
            if len(facts) == 1:
                return {"kind": "atom", "atoms": facts}
    return None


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
    raw_disjunctions: list[list[Atom]] | None = None,
    forbidden: list[Atom] | None = None,
) -> dict[str, Any]:
    """Instantiates `X`-rules & `X`-disjunctions over episode entities and binarizes >=3-premise rules into Horn triples."""
    neg_q_atom: Atom = (q_atom[0], q_atom[1], 1 - q_atom[2])
    q_prems = list(dict.fromkeys(query_prems or []))
    raw_disjs = list(raw_disjunctions or [])
    var_tokens = {"x", "someone", "something", "it", "they"}

    entities: set[str] = set()
    for a in raw_facts + q_prems + [q_atom] + list(forbidden or []):
        if a[0] not in var_tokens:
            entities.add(a[0])
    for prems, concl in raw_rules:
        for a in prems + [concl]:
            if a[0] not in var_tokens:
                entities.add(a[0])
    for disj in raw_disjs:
        for a in disj:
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
        if p == q:
            q = TRUE_ATOM
        if p == c or q == c:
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

    grounded_disjs: list[tuple[Atom, ...]] = []
    seen_d: set[tuple[Atom, ...]] = set()
    for disj in raw_disjs:
        has_var = any(a[0] in var_tokens for a in disj)
        inst_ents = ent_list if has_var else [ent_list[0]]
        for e in inst_ents:
            gd = tuple(dict.fromkeys(_subst(a, e) for a in disj))
            if len(gd) < 2:
                continue
            if gd not in seen_d:
                seen_d.add(gd)
                grounded_disjs.append(gd)
            # Every 2-way disjunction `A || B` soundly entails `NOT A => B` and `NOT B => A`
            if len(gd) == 2:
                a0, a1 = gd[0], gd[1]
                _add((a0[0], a0[1], 1 - a0[2]), TRUE_ATOM, a1)
                _add((a1[0], a1[1], 1 - a1[2]), TRUE_ATOM, a0)

    return {
        "axioms": axioms,
        "rules": grounded_rules,
        "disjunctions": grounded_disjs,
        "entities": ent_list,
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
