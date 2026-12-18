"""
Relational First-Order Logic (n-ary `P(x, y)`) Grounder & Soft VSA Solver (`ebt_jepa/relational_fol.py`):

Extends `ebt_jepa` beyond unary `(subj, pred, pol)` to full relational FOL (`P(x, y)`, `∀x ∀y`,
`∃x`, `¬`, `∧`, `∨`, `⊕` XOR, `→`, `↔`) compiled into:
  - 2-ary Bochner/FHRR phase-bound embeddings `(subj, pred, obj, pol)` on `S^{D-1}`
  - Grounded Horn triples + k-ary disjunctions solved by `solve_disjunctive_cosine_fc`
    (Unit Propagation + Case-Splitting + val-calibrated Reductio with Consistency Guard).
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product
import re
from typing import Any

import torch

from .fhrr import FHRRAtomProjector, IntraWordByteJL
from .hopfield_dag import HornProblem, solve_disjunctive_cosine_fc

# Relational atom: (arg1/subj, predicate, arg2/obj, polarity: 0=AFF, 1=NEG)
RelAtom = tuple[str, str, str, int]
REL_TRUE: RelAtom = ("__true__", "__always__", "__unary__", 0)
UNARY_OBJ = "__unary__"


def neg_rel(a: RelAtom) -> RelAtom:
    return (a[0], a[1], a[2], 1 - a[3])


# ==================== RECURSIVE-DESCENT FOL AST PARSER ====================

@dataclass(frozen=True)
class FolLit:
    pred: str
    args: tuple[str, ...]
    pol: int = 0  # 0=AFF, 1=NEG

    def negate(self) -> "FolLit":
        return FolLit(self.pred, self.args, 1 - self.pol)

    def to_rel_atom(self) -> RelAtom:
        if len(self.args) == 0:
            return ("__global__", self.pred, UNARY_OBJ, self.pol)
        if len(self.args) == 1:
            return (self.args[0], self.pred, UNARY_OBJ, self.pol)
        if len(self.args) == 2:
            return (self.args[0], self.pred, self.args[1], self.pol)
        return (self.args[0], self.pred, "|".join(self.args[1:]), self.pol)


@dataclass(frozen=True)
class FolNot:
    child: Any


@dataclass(frozen=True)
class FolBin:
    op: str  # "AND", "OR", "XOR", "IMP", "IFF"
    left: Any
    right: Any


@dataclass(frozen=True)
class FolQuant:
    q: str  # "ALL" or "EXISTS"
    var: str
    body: Any


_TOKEN_RE = re.compile(
    r"\s*(?:"
    r"(∀|∃|¬|∧|∨|⊕|→|↔|->|<->|≠|!=|<=|>=|=|\(|\)|,|\.)"
    r"|([A-Za-z_\u0400-\u04FF][A-Za-z0-9_\-\u0400-\u04FF']*)"
    r"|([0-9]+(?:\.[0-9]+)?)"
    r")"
)

_SKOLEM_FN_RE = re.compile(r"^(__sk\d+)\(([^()]*)\)__$")


def _is_param_skolem(arg: str) -> bool:
    return _SKOLEM_FN_RE.match(arg) is not None


def _subst_skolem_term(arg: str, env: dict[str, str], *, flatten: bool = False) -> str:
    m = _SKOLEM_FN_RE.match(arg)
    if not m:
        return env.get(arg, arg)
    sk_base, raw_vars = m.group(1), m.group(2)
    parts = [v for v in raw_vars.split(",") if v]
    mapped = [env.get(v, v) for v in parts]
    # Flatten once all Skolem dependencies are bound (or unconditionally during grounding).
    if flatten or (parts and all(v in env for v in parts)):
        return f"{sk_base}_{'_'.join(mapped)}__"
    return f"{sk_base}({','.join(mapped)})__"


def _term_free_vars(arg: str, uvars_set: set[str]) -> set[str]:
    m = _SKOLEM_FN_RE.match(arg)
    if m:
        return {v for v in m.group(2).split(",") if v in uvars_set}
    return {arg} if arg in uvars_set else set()


def split_camel_case(s: str) -> str:
    """Converts CamelCase/snake_case FOL identifiers into natural words for pretrained embedders."""
    if s.startswith("__") and s.endswith("__"):
        return s
    s = s.replace("_", " ").replace("-", " ")
    s = re.sub(r"([a-z])([A-Z])", r"\1 \2", s)
    s = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1 \2", s)
    return re.sub(r"\s+", " ", s).strip().lower()


def _normalize_fol_text(s: str) -> str:
    s = s.strip()
    s = s.replace("<->", "↔").replace("<=>", "↔").replace("⇔", "↔")
    s = s.replace("->", "→").replace("=>", "→")
    s = s.replace("!=", "≠")
    s = s.replace("~", "¬").replace("!", "¬")
    s = s.replace("&", "∧").replace("&&", "∧")
    s = s.replace("||", "∨").replace("|", "∨")
    s = s.replace("^", "⊕").replace("⊻", "⊕")
    return s


class _FolParser:
    def __init__(self, tokens: list[str]):
        self.toks = tokens
        self.pos = 0

    def peek(self) -> str | None:
        return self.toks[self.pos] if self.pos < len(self.toks) else None

    def pop(self) -> str:
        t = self.toks[self.pos]
        self.pos += 1
        return t

    def parse(self) -> Any:
        node = self._parse_iff()
        if self.pos != len(self.toks):
            raise ValueError(f"Trailing tokens: {self.toks[self.pos:]}")
        return node

    def _parse_iff(self) -> Any:
        left = self._parse_imp()
        while self.peek() == "↔":
            self.pop()
            right = self._parse_imp()
            left = FolBin("IFF", left, right)
        return left

    def _parse_imp(self) -> Any:
        left = self._parse_xor()
        if self.peek() == "→":
            self.pop()
            right = self._parse_imp()
            return FolBin("IMP", left, right)
        return left

    def _parse_xor(self) -> Any:
        left = self._parse_or()
        while self.peek() == "⊕":
            self.pop()
            right = self._parse_or()
            left = FolBin("XOR", left, right)
        return left

    def _parse_or(self) -> Any:
        left = self._parse_and()
        while self.peek() == "∨":
            self.pop()
            right = self._parse_and()
            left = FolBin("OR", left, right)
        return left

    def _parse_and(self) -> Any:
        left = self._parse_unary()
        while self.peek() == "∧":
            self.pop()
            right = self._parse_unary()
            left = FolBin("AND", left, right)
        return left

    def _parse_unary(self) -> Any:
        t = self.peek()
        if t is None:
            raise ValueError("Unexpected EOF in FOL")
        if t == "¬":
            self.pop()
            return FolNot(self._parse_unary())
        if t in ("∀", "∃"):
            self.pop()
            q = "ALL" if t == "∀" else "EXISTS"
            var_tok = self.pop()
            if self.peek() == ".":
                self.pop()
            body = self._parse_unary()
            return FolQuant(q, var_tok, body)
        if t == "(":
            self.pop()
            node = self._parse_iff()
            if self.peek() == ")":
                self.pop()
            return node
        # Predicate application `Pred(a1, a2, ...)` or equality `a = b` or bare atom
        name = self.pop()
        if self.peek() == "=":
            self.pop()
            rhs = self.pop()
            return FolLit(pred="__eq__", args=(name.lower(), rhs.lower()), pol=0)
        if self.peek() in ("!=", "≠"):
            self.pop()
            rhs = self.pop()
            return FolLit(pred="__eq__", args=(name.lower(), rhs.lower()), pol=1)
        if self.peek() == "(":
            self.pop()
            args: list[str] = []
            stop_ops = {")", "∧", "∨", "⊕", "→", "↔"}
            while self.peek() is not None and self.peek() not in stop_ops:
                if self.peek() == ",":
                    self.pop()
                    continue
                arg_tok = self.pop()
                # Handle nested function-like term `f(x)` by flattening to `f_x`
                if self.peek() == "(":
                    self.pop()
                    inner = []
                    while self.peek() is not None and self.peek() not in stop_ops:
                        if self.peek() != ",":
                            inner.append(self.pop())
                        else:
                            self.pop()
                    if self.peek() == ")":
                        self.pop()
                    arg_tok = f"{arg_tok}_{'_'.join(inner)}"
                args.append(arg_tok)
            if self.peek() == ")":
                self.pop()
            return FolLit(pred=name.lower(), args=tuple(a.lower() for a in args), pol=0)
        return FolLit(pred=name.lower(), args=(), pol=0)


def parse_fol_ast(formula: str) -> Any | None:
    s = _normalize_fol_text(formula)
    if not s:
        return None
    toks = [m.group(1) or m.group(2) or m.group(3) for m in _TOKEN_RE.finditer(s)]
    if not toks:
        return None
    try:
        return _FolParser(toks).parse()
    except Exception:
        return None


def _subst_ast(node: Any, env: dict[str, str]) -> Any:
    if isinstance(node, FolLit):
        return FolLit(node.pred, tuple(_subst_skolem_term(a, env) for a in node.args), node.pol)
    if isinstance(node, FolNot):
        return FolNot(_subst_ast(node.child, env))
    if isinstance(node, FolBin):
        return FolBin(node.op, _subst_ast(node.left, env), _subst_ast(node.right, env))
    if isinstance(node, FolQuant):
        sub_env = {k: v for k, v in env.items() if k != node.var.lower()}
        return FolQuant(node.q, node.var, _subst_ast(node.body, sub_env))
    return node


def _to_nnf(node: Any) -> Any:
    """Converts a FOL AST to Negation Normal Form (eliminating IMP, IFF, XOR, pushing NOT inward)."""
    if isinstance(node, FolLit):
        return node
    if isinstance(node, FolNot):
        c = node.child
        if isinstance(c, FolLit):
            return c.negate()
        if isinstance(c, FolNot):
            return _to_nnf(c.child)
        if isinstance(c, FolBin):
            if c.op == "AND":
                return FolBin("OR", _to_nnf(FolNot(c.left)), _to_nnf(FolNot(c.right)))
            if c.op == "OR":
                return FolBin("AND", _to_nnf(FolNot(c.left)), _to_nnf(FolNot(c.right)))
            if c.op == "IMP":
                return FolBin("AND", _to_nnf(c.left), _to_nnf(FolNot(c.right)))
            if c.op == "IFF":
                # NOT (A <-> B) == (A AND NOT B) OR (NOT A AND B)
                return _to_nnf(FolBin("XOR", c.left, c.right))
            if c.op == "XOR":
                # NOT (A xor B) == (A <-> B)
                return _to_nnf(FolBin("IFF", c.left, c.right))
        if isinstance(c, FolQuant):
            nq = "EXISTS" if c.q == "ALL" else "ALL"
            return FolQuant(nq, c.var, _to_nnf(FolNot(c.body)))
        return node
    if isinstance(node, FolBin):
        if node.op in ("AND", "OR"):
            return FolBin(node.op, _to_nnf(node.left), _to_nnf(node.right))
        if node.op == "IMP":
            return FolBin("OR", _to_nnf(FolNot(node.left)), _to_nnf(node.right))
        if node.op == "IFF":
            a, b = node.left, node.right
            return FolBin(
                "AND",
                _to_nnf(FolBin("IMP", a, b)),
                _to_nnf(FolBin("IMP", b, a)),
            )
        if node.op == "XOR":
            a, b = node.left, node.right
            return FolBin(
                "AND",
                _to_nnf(FolBin("OR", a, b)),
                _to_nnf(FolBin("OR", FolNot(a), FolNot(b))),
            )
    if isinstance(node, FolQuant):
        return FolQuant(node.q, node.var, _to_nnf(node.body))
    return node


def _skolemize_and_drop_univ(
    node: Any,
    univ_vars: list[str],
    sk_counter: list[int],
) -> tuple[Any, list[str]]:
    """Skolemizes existentials (tracking dependencies as flat constant/function names) and collects universal vars."""
    if isinstance(node, FolLit):
        return node, list(univ_vars)
    if isinstance(node, FolBin):
        l_n, l_v = _skolemize_and_drop_univ(node.left, univ_vars, sk_counter)
        r_n, r_v = _skolemize_and_drop_univ(node.right, univ_vars, sk_counter)
        all_v = list(dict.fromkeys(l_v + r_v))
        return FolBin(node.op, l_n, r_n), all_v
    if isinstance(node, FolQuant):
        v = node.var.lower()
        if node.q == "ALL":
            # Rename shadowed var cleanly if already bound
            if v in univ_vars:
                v2 = f"{v}_{len(univ_vars)}"
                body = _subst_ast(node.body, {v: v2})
                return _skolemize_and_drop_univ(body, univ_vars + [v2], sk_counter)
            return _skolemize_and_drop_univ(node.body, univ_vars + [v], sk_counter)
        # EXISTS: replace with a fresh Skolem constant (0-ary) or parameterized Skolem term (inside ∀)
        sk_counter[0] += 1
        if univ_vars:
            sk_name = f"__sk{sk_counter[0]}({','.join(univ_vars)})__"
        else:
            sk_name = f"__sk{sk_counter[0]}__"
        body = _subst_ast(node.body, {v: sk_name})
        return _skolemize_and_drop_univ(body, univ_vars, sk_counter)
    return node, list(univ_vars)


def _distribute_or_to_cnf(node: Any, *, max_clauses: int = 16) -> list[list[FolLit]]:
    """Converts a quantifier-free NNF formula into a list of CNF clauses (capped to avoid blowup)."""
    if isinstance(node, FolLit):
        return [[node]]
    if isinstance(node, FolBin):
        if node.op == "AND":
            res = _distribute_or_to_cnf(node.left, max_clauses=max_clauses)
            res.extend(_distribute_or_to_cnf(node.right, max_clauses=max_clauses))
            return res[:max_clauses]
        if node.op == "OR":
            lc = _distribute_or_to_cnf(node.left, max_clauses=max_clauses)
            rc = _distribute_or_to_cnf(node.right, max_clauses=max_clauses)
            out: list[list[FolLit]] = []
            for a in lc:
                for b in rc:
                    merged = list(dict.fromkeys(a + b))
                    # Drop tautological clauses (L v NOT L)
                    lset = set(merged)
                    if any(lit.negate() in lset for lit in merged):
                        continue
                    out.append(merged)
                    if len(out) >= max_clauses:
                        return out
            return out
    return []


def _collect_constants(node: Any, bound: set[str], out: set[str]) -> None:
    if isinstance(node, FolLit):
        for a in node.args:
            if a not in bound and not _is_param_skolem(a):
                out.add(a)
    elif isinstance(node, FolNot):
        _collect_constants(node.child, bound, out)
    elif isinstance(node, FolBin):
        _collect_constants(node.left, bound, out)
        _collect_constants(node.right, bound, out)
    elif isinstance(node, FolQuant):
        _collect_constants(node.body, bound | {node.var.lower()}, out)


def compile_fol_clauses(
    premise_formulas: list[str],
    *,
    extra_asts: list[Any] | None = None,
    max_entities: int = 8,
    max_grounded_rules: int = 400,
    max_grounded_disjs: int = 96,
) -> tuple[list[RelAtom], list[tuple[RelAtom, RelAtom, RelAtom]], list[tuple[RelAtom, ...]], list[str]]:
    """
    Compiles a list of FOL formulas (supporting unary + binary/n-ary `P(x, y)`, `∀`, `∃`,
    `∧`, `∨`, `⊕`, `→`, `↔`) into grounded:
      - `axioms`: list[RelAtom]
      - `rules`: list[(P, Q, C)] binary Horn triples (with `REL_TRUE` for unary implications)
      - `disjunctions`: list[tuple[RelAtom, ...]] for k-ary VSA Unit Propagation & Case-Splitting
      - `entities`: list[str] discovered episode domain constants + Skolem witnesses
    """
    sk_counter = [0]
    asts: list[Any] = []
    for f in premise_formulas:
        a = parse_fol_ast(f)
        if a is not None:
            asts.append(a)
    if extra_asts:
        asts.extend(a for a in extra_asts if a is not None)

    # 1. Convert all formulas to NNF, Skolemize existentials, extract CNF clauses with free universal vars
    clause_specs: list[tuple[list[str], list[FolLit]]] = []
    constants: set[str] = set()
    eq_pairs: list[tuple[str, str]] = []
    for a in asts:
        nnf = _to_nnf(a)
        qf, uvars = _skolemize_and_drop_univ(nnf, [], sk_counter)
        _collect_constants(qf, set(uvars), constants)
        uvars_set = set(uvars)
        for cl in _distribute_or_to_cnf(qf, max_clauses=16):
            # Capture ground equalities `a = b` (unit positive __eq__ without universal vars)
            if len(cl) == 1 and cl[0].pred == "__eq__" and cl[0].pol == 0 and len(cl[0].args) == 2:
                u, v = cl[0].args
                if u not in uvars_set and v not in uvars_set and not _is_param_skolem(u) and not _is_param_skolem(v):
                    eq_pairs.append((u, v))
                    continue
            used_v = [
                v for v in uvars
                if any(v in _term_free_vars(arg, uvars_set) for lit in cl for arg in lit.args)
            ]
            clause_specs.append((used_v, cl))

    # Build canonical entity alias map from ground equalities `a = b`
    alias_map: dict[str, str] = {}
    if eq_pairs:
        parent_e: dict[str, str] = {}

        def _find_e(x: str) -> str:
            while parent_e.get(x, x) != x:
                parent_e[x] = parent_e.get(parent_e[x], parent_e[x])
                x = parent_e[x]
            return x

        for u, v in eq_pairs:
            ru, rv = _find_e(u), _find_e(v)
            if ru != rv:
                parent_e[rv] = ru
        for c_name in list(constants):
            rc = _find_e(c_name)
            if rc != c_name:
                alias_map[c_name] = rc
        constants = {_find_e(c_name) for c_name in constants}

    if not constants:
        constants.add("__c0__")
    # Put real constants ahead of __sk* (ASCII '_' < 'a') so Skolem witnesses never evict entities.
    ent_list = sorted(constants, key=lambda c: (c.startswith("__sk"), c))[: int(max_entities)]

    axioms: list[RelAtom] = [REL_TRUE]
    seen_ax: set[RelAtom] = {REL_TRUE}
    rules: list[tuple[RelAtom, RelAtom, RelAtom]] = []
    seen_r: set[tuple[RelAtom, RelAtom, RelAtom]] = set()
    disjunctions: list[tuple[RelAtom, ...]] = []
    seen_d: set[tuple[RelAtom, ...]] = set()
    tmp_id = 0

    def _add_rule(p: RelAtom, q: RelAtom, c: RelAtom) -> None:
        if len(rules) >= max_grounded_rules:
            return
        if p == c or q == c or p == q:
            return
        key = (p, q, c) if p <= q else (q, p, c)
        if key not in seen_r:
            seen_r.add(key)
            rules.append((p, q, c))

    def _add_horn_implication(prems: list[RelAtom], concl: RelAtom) -> None:
        nonlocal tmp_id
        if len(prems) == 1:
            _add_rule(prems[0], REL_TRUE, concl)
        elif len(prems) == 2:
            _add_rule(prems[0], prems[1], concl)
        else:
            cur = prems[0]
            for p_mid in prems[1:-1]:
                tmp_id += 1
                nxt: RelAtom = (concl[0], f"__conj_{tmp_id}__", UNARY_OBJ, 0)
                _add_rule(cur, p_mid, nxt)
                cur = nxt
            _add_rule(cur, prems[-1], concl)

    # 2. Ground clauses over episode entities (supports 0, 1, 2, or 3 universal variables!)
    for uvars, cl in clause_specs:
        if len(uvars) == 0:
            combos = [{}]
        elif len(uvars) == 1:
            combos = [{uvars[0]: e} for e in ent_list]
        elif len(uvars) == 2:
            sub_e = ent_list[: min(len(ent_list), 6)]
            combos = [{uvars[0]: e1, uvars[1]: e2} for e1, e2 in product(sub_e, sub_e)]
        else:
            sub_e = ent_list[: min(len(ent_list), 4)]
            combos = [dict(zip(uvars[:3], tup)) for tup in product(sub_e, repeat=min(3, len(uvars)))]

        for env in combos:
            glits = []
            trivially_true = False
            for lit in cl:
                g_args = tuple(
                    alias_map.get(t, t)
                    for t in (_subst_skolem_term(arg, env, flatten=True) for arg in lit.args)
                )
                # Evaluate ground equality/inequality literals `a = b` / `a != b` directly
                if lit.pred == "__eq__" and len(g_args) == 2:
                    eq_hold = g_args[0] == g_args[1]
                    lit_true = eq_hold if lit.pol == 0 else (not eq_hold)
                    if lit_true:
                        trivially_true = True
                        break
                    continue
                glits.append(FolLit(lit.pred, g_args, lit.pol).to_rel_atom())
            if trivially_true or not glits:
                continue
            glits = list(dict.fromkeys(glits))
            if len(glits) == 1:
                a0 = glits[0]
                if a0 not in seen_ax:
                    seen_ax.add(a0)
                    axioms.append(a0)
            elif len(glits) == 2:
                a0, a1 = glits[0], glits[1]
                # A v B soundly yields BOTH contrapositive rules: NOT A => B and NOT B => A
                _add_rule(neg_rel(a0), REL_TRUE, a1)
                _add_rule(neg_rel(a1), REL_TRUE, a0)
                dkey = tuple(sorted((a0, a1)))
                if dkey not in seen_d and len(disjunctions) < max_grounded_disjs:
                    seen_d.add(dkey)
                    disjunctions.append(dkey)
            elif 3 <= len(glits) <= 7:
                # Store k-ary disjunction for Unit Propagation AND emit Horn contrapositives for len==3
                dkey = tuple(sorted(glits))
                if dkey not in seen_d and len(disjunctions) < max_grounded_disjs:
                    seen_d.add(dkey)
                    disjunctions.append(dkey)
                if len(glits) == 3:
                    a0, a1, a2 = glits
                    _add_horn_implication([neg_rel(a0), neg_rel(a1)], a2)
                    _add_horn_implication([neg_rel(a0), neg_rel(a2)], a1)
                    _add_horn_implication([neg_rel(a1), neg_rel(a2)], a0)

    return axioms, rules, disjunctions, ent_list


def _index_relational_atoms(
    axioms: list[RelAtom],
    rules: list[tuple[RelAtom, RelAtom, RelAtom]],
    disjunctions: list[tuple[RelAtom, ...]],
    extra_atoms: list[RelAtom],
) -> tuple[list[RelAtom], dict[RelAtom, int], dict[int, int]]:
    raw_all: list[RelAtom] = list(axioms) + list(extra_atoms)
    for p, q, c in rules:
        raw_all.extend([p, q, c])
    for d in disjunctions:
        raw_all.extend(list(d))

    paired: list[RelAtom] = []
    for a in raw_all:
        paired.append(a)
        if a != REL_TRUE:
            paired.append(neg_rel(a))
    uniq = list(dict.fromkeys(paired))
    a2i = {a: i for i, a in enumerate(uniq)}
    neg_map = {a2i[a]: a2i[neg_rel(a)] for a in uniq if a != REL_TRUE}
    return uniq, a2i, neg_map


@torch.no_grad()
def _build_relational_vsa_space(
    axioms: list[RelAtom],
    rules: list[tuple[RelAtom, RelAtom, RelAtom]],
    disjunctions: list[tuple[RelAtom, ...]],
    extra_atoms: list[RelAtom],
    proj: FHRRAtomProjector,
    vec_fn,
    *,
    cleanup_beta: float = 24.0,
) -> tuple[torch.Tensor, dict[RelAtom, int], dict[int, int]]:
    dev = next(proj.buffers()).device
    uniq, a2i, neg_map = _index_relational_atoms(axioms, rules, disjunctions, extra_atoms)

    all_strs = sorted({a[0] for a in uniq} | {a[1] for a in uniq} | {a[2] for a in uniq})
    svecs = vec_fn(all_strs)
    e_sub = torch.stack([svecs[a[0]] for a in uniq], dim=0).to(dev)
    e_prd = torch.stack([svecs[a[1]] for a in uniq], dim=0).to(dev)
    e_obj = torch.stack([svecs[a[2]] for a in uniq], dim=0).to(dev)
    pol_i = torch.tensor([a[3] for a in uniq], device=dev, dtype=torch.long)

    u_sub = torch.stack([svecs[s] for s in sorted({a[0] for a in uniq})], dim=0).to(dev)
    u_prd = torch.stack([svecs[p] for p in sorted({a[1] for a in uniq})], dim=0).to(dev)
    u_obj = torch.stack([svecs[o] for o in sorted({a[2] for a in uniq})], dim=0).to(dev)

    Z = proj.bind(
        e_sub,
        e_prd,
        pol_i,
        e_obj=e_obj,
        mem_subj=u_sub,
        mem_pred=u_prd,
        mem_obj=u_obj,
        cleanup_beta=cleanup_beta,
    )
    return Z, a2i, neg_map


@torch.no_grad()
def _check_unsat_vsa(
    axioms: list[RelAtom],
    rules: list[tuple[RelAtom, RelAtom, RelAtom]],
    disjunctions: list[tuple[RelAtom, ...]],
    proj: FHRRAtomProjector,
    vec_fn,
    *,
    cos_threshold: float = 0.88,
    contra_cos_threshold: float = 0.95,
    enable_disj_split: bool = True,
    max_split_depth: int = 2,
    mode: str = "soft_vsa",
) -> float:
    """
    Tests whether `(axioms, rules, disjunctions)` derives a contradiction in 2-ary FHRR VSA space
    (or exact identity space when `mode="exact"`) via Unit Propagation + active 2-level DPLL
    Case-Splitting (only splitting unsatisfied disjunctions).
    Returns `energy = -9.95 * contra_cos` (<= tau means UNSAT / refuted!).
    """
    from .hopfield_dag import _cosine_closure_ids, _max_contradiction_cos

    if mode not in ("soft_vsa", "exact"):
        raise ValueError(f"Unsupported mode {mode!r}; expected 'soft_vsa' or 'exact'")

    if mode == "exact":
        uniq, a2i, neg_map = _index_relational_atoms(axioms, rules, disjunctions, [])
        S_mat = torch.eye(len(uniq), dtype=torch.float32)
        Z = S_mat
    else:
        Z, a2i, neg_map = _build_relational_vsa_space(axioms, rules, disjunctions, [], proj, vec_fn)
        # Precompute similarity matrix ONCE on CPU (small N <= 400 -> eliminates all CUDA sync overhead!)
        S_mat = torch.matmul(Z, Z.T).cpu()
    ax_ids = [a2i[a] for a in axioms]
    r_ids = [(a2i[p], a2i[q], a2i[c]) for p, q, c in rules]
    d_ids = [tuple(a2i[a] for a in d) for d in disjunctions]

    def _search(cur_ax: list[int], depth: int) -> float:
        proved = _cosine_closure_ids(
            Z,
            cur_ax,
            r_ids,
            [],
            disjunctions=d_ids,
            neg_map=neg_map,
            sim_matrix=S_mat,
            max_waves=10,
            cos_threshold=cos_threshold,
        )
        c0 = _max_contradiction_cos(Z, proved, neg_map, sim_matrix=S_mat)
        if c0 >= float(contra_cos_threshold) or not enable_disj_split or depth <= 0 or not d_ids:
            return c0

        # Select ONLY active (unsatisfied) 2-way / 3-way disjunctions (neither disjunct already proved)
        max_to_pr = S_mat[:, proved].max(dim=-1).values.tolist()
        active: list[tuple[int, ...]] = []
        for disj in d_ids:
            if len(disj) < 2 or len(disj) > 3:
                continue
            if max(max_to_pr[d] for d in disj) < float(cos_threshold):
                active.append(disj)
        # Prefer 2-way disjunctions first (lowest branching factor)
        active.sort(key=len)

        best_c = c0
        cap = 6 if depth == max_split_depth else 3
        for disj in active[:cap]:
            branch_cs = []
            for d_id in disj:
                cb = _search(proved + [d_id], depth - 1)
                branch_cs.append(cb)
                if cb < best_c and cb < float(contra_cos_threshold):
                    break  # Short-circuit: this split cannot beat best_c
            if len(branch_cs) == len(disj):
                c_min = min(branch_cs)
                if c_min > best_c:
                    best_c = c_min
                    if best_c >= float(contra_cos_threshold):
                        return best_c
        return best_c

    return -9.95 * _search(ax_ids, int(max_split_depth))


@torch.no_grad()
def score_relational_fol_vsa(
    premise_formulas: list[str],
    conclusion_formula: str,
    proj: FHRRAtomProjector,
    vec_fn,
    *,
    cos_threshold: float = 0.88,
    contra_cos_threshold: float = 0.96,
    enable_disj_split: bool = True,
    mode: str = "soft_vsa",
) -> tuple[float, float, dict[str, Any]]:
    """
    Universal Refutation-Based 2-ary Soft VSA FOL Reasoner:
      - First checks **Base Consistency Guard** on `T`: if `T` alone is already contradictory
        (`base_contra >= contra_cos_threshold`), disables refutation to prevent explosion!
      - **Entailment (`True`):** tests whether `T U {NOT Conclusion}` is UNSAT in 2-ary VSA space!
        (Handles arbitrary `∀`, `∃`, `∧`, `∨`, `⊕`, `→`, `↔`, and `P(x, y)` uniformly by classical
        First-Order Refutation Completeness!)
      - **Refutation (`False`):** tests whether `T U {Conclusion}` is UNSAT in 2-ary VSA space!
      - `mode`: `"soft_vsa"` (default, Bochner/FHRR phase-bound embeddings) or `"exact"` (identity
        similarity matrix `torch.eye(len(uniq))`, skipping FHRR RFF noise).
      - Returns `(energy_true, energy_false, meta)`.
    """
    if mode not in ("soft_vsa", "exact"):
        raise ValueError(f"Unsupported mode {mode!r}; expected 'soft_vsa' or 'exact'")

    c_ast = parse_fol_ast(conclusion_formula)
    if c_ast is None:
        return 0.0, 0.0, {"parse_ok": False, "base_inconsistent": False}

    # 1. Base consistency guard on premises T alone
    base_ax, base_r, base_d, base_ents = compile_fol_clauses(premise_formulas)
    e_base = _check_unsat_vsa(
        base_ax,
        base_r,
        base_d,
        proj,
        vec_fn,
        cos_threshold=cos_threshold,
        contra_cos_threshold=contra_cos_threshold,
        enable_disj_split=enable_disj_split,
        mode=mode,
    )
    if e_base <= -9.95 * float(contra_cos_threshold):
        # Fallback to direct atomic forward-chaining only (no refutation explosion on noisy base!)
        lit_nnf = _to_nnf(c_ast)
        if isinstance(lit_nnf, FolLit):
            ga = lit_nnf.to_rel_atom()
            if mode == "exact":
                uniq, a2i, neg_map = _index_relational_atoms(base_ax, base_r, base_d, [ga])
                Z = torch.eye(len(uniq), dtype=torch.float32)
            else:
                Z, a2i, neg_map = _build_relational_vsa_space(base_ax, base_r, base_d, [ga], proj, vec_fn)
            ax_ids = [a2i[a] for a in base_ax]
            r_ids = [(a2i[p], a2i[q], a2i[c]) for p, q, c in base_r]
            rq = solve_disjunctive_cosine_fc(
                HornProblem(axioms=ax_ids, rules=r_ids, goal=a2i[ga]),
                Z,
                disjunctions=[],
                neg_map=neg_map,
                enable_disj_split=False,
                enable_reductio=False,
                cos_threshold=cos_threshold,
            )
            rnq = solve_disjunctive_cosine_fc(
                HornProblem(axioms=ax_ids, rules=r_ids, goal=a2i[neg_rel(ga)]),
                Z,
                disjunctions=[],
                neg_map=neg_map,
                enable_disj_split=False,
                enable_reductio=False,
                cos_threshold=cos_threshold,
            )
            return float(rq["energy_per_step"]), float(rnq["energy_per_step"]), {
                "parse_ok": True,
                "base_inconsistent": True,
            }
        return 0.0, 0.0, {"parse_ok": True, "base_inconsistent": True}

    # 2. Entailment (`True`): T U {NOT Conclusion} |- CONTRADICTION
    ax_t, r_t, d_t, _ = compile_fol_clauses(premise_formulas, extra_asts=[FolNot(c_ast)])
    e_true = _check_unsat_vsa(
        ax_t,
        r_t,
        d_t,
        proj,
        vec_fn,
        cos_threshold=cos_threshold,
        contra_cos_threshold=contra_cos_threshold,
        enable_disj_split=enable_disj_split,
        mode=mode,
    )

    # 3. Refutation (`False`): T U {Conclusion} |- CONTRADICTION
    ax_f, r_f, d_f, _ = compile_fol_clauses(premise_formulas, extra_asts=[c_ast])
    e_false = _check_unsat_vsa(
        ax_f,
        r_f,
        d_f,
        proj,
        vec_fn,
        cos_threshold=cos_threshold,
        contra_cos_threshold=contra_cos_threshold,
        enable_disj_split=enable_disj_split,
        mode=mode,
    )
    return float(e_true), float(e_false), {
        "parse_ok": True,
        "base_inconsistent": False,
        "n_entities": len(base_ents),
        "n_rules": len(base_r),
        "n_disjs": len(base_d),
    }


def make_byte_jl_vec_fn(jl: IntraWordByteJL, device: str | torch.device = "cpu"):
    def _fn(strs: list[str]) -> dict[str, torch.Tensor]:
        if not strs:
            return {}
        vecs = jl.encode_strings(strs, device=device)
        return {s: vecs[i] for i, s in enumerate(strs)}

    return _fn
