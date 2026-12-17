"""
Phase 4 Breakthrough Test (`phase4_horn_dag_ebm.py`):
Continuous Hopfield-IRED Reasoning over **Horn-Clause DAGs (`A ^ B -> C`)** with:
  - Conjunctive hyperedges (2 simultaneous premises `x_s, y_s` -> conclusion `w_s`),
  - Dynamic grounding energy `E_ground(x_s, y_s | Axioms U {w_1..w_{s-1}})` (simultaneous
    differentiable forward + backward chaining across arbitrary DAG topology!),
  - Distractor rules (12..22 noise rules per episode),
  - Contradictions / forbidden intermediate lemmas (forcing detour proofs!),
  - Zero-shot brand-new unseen rule bases on EVERY test episode,
  - Cross-lingual `RU -> EN` logical proof (`H5`: English rules, Russian axioms/goal/forbid!).

Includes:
  - `Oracle_ForwardChain` (exact symbolic forward-chaining upper bound = 100% on clean symbols)
  - `Hopfield_Horn_IRED` (0 learned rule-graph params, 0 symbolic search!) at `M = 1, 4, 32`
  - **Temperature & Saddle-Point Ablation** (directly testing whether `beta` annealing breaks
    dual-premise retention `A ^ B`):
      1. `IRED_Anneal (beta: 2.5 -> 26, smooth jump)` (full proposed energy)
      2. `Fixed_High_Beta (beta=26, no annealing)`    (tests saddle traps!)
      3. `Fixed_Low_Beta (beta=4, too hot)`           (tests fuzzy premise blur!)
      4. `No_Pairwise_Bridge (only linear + a*b*c)`   (tests conjunction saddle bridge!)
  - System-2 compute scaling curve `K = 1 -> 5 -> 15 -> 40 -> 80` on `H2_Deep_DAG` and `H5_RU2EN`!

Usage:
  python -X utf8 -u phase4_horn_dag_ebm.py --smoke
  python -X utf8 -u phase4_horn_dag_ebm.py --full
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from encoder import train_and_freeze_encoder
from run_exp import RESULTS_DIR
from world import N_STATES


# ---------------------------------------------------------------------------
# Horn-Clause DAG World Generator, Symbolic Oracle & Exact Verifier
# ---------------------------------------------------------------------------

@dataclass
class HornTask:
    axioms: list[int]                    # initial known facts A
    rules: list[tuple[int, int, int]]    # Horn rules (p, q, c) meaning p ^ q -> c (unordered {p, q})
    goal: int                            # target fact to prove
    forbidden: list[int]                 # forbidden/contradictory facts (must NOT be used or derived!)
    proof_steps: int                     # target number of proof steps S
    gt_proof: list[tuple[int, int, int]] # one verified ground-truth proof [(x_s, y_s, w_s), ...]
    split: str


def symbolic_forward_chain_oracle(task: HornTask) -> list[tuple[int, int, int]] | None:
    """
    100% exact symbolic forward-chaining upper bound (respecting `forbidden`).
    Returns a valid proof sequence if `task.goal` is provable from `task.axioms`, else None.
    """
    forb = set(task.forbidden)
    if task.goal in forb:
        return None
    known = {a for a in task.axioms if a not in forb}
    if task.goal in known:
        return []
    derived_by: dict[int, tuple[int, int, int]] = {}
    changed = True
    while changed and task.goal not in known:
        changed = False
        for p, q, c in task.rules:
            if c in known or c in forb:
                continue
            if p in known and q in known:
                known.add(c)
                derived_by[c] = (p, q, c)
                changed = True
                if c == task.goal:
                    break
    if task.goal not in known:
        return None
    # Topological backtrack of minimal proof DAG
    proof: list[tuple[int, int, int]] = []
    visited: set[int] = set()

    def _collect(node: int) -> None:
        if node in visited or node not in derived_by:
            return
        p, q, c = derived_by[node]
        _collect(p)
        _collect(q)
        visited.add(node)
        proof.append((p, q, c))

    _collect(task.goal)
    return proof


def verify_horn_proof(
    pred_steps: list[tuple[int, int, int]],
    task: HornTask,
) -> dict[str, Any]:
    """
    Strict external verifier for a predicted S-step Horn proof `[(x_s, y_s, w_s)]`:
      - Every step's rule `{x_s, y_s} -> w_s` must exist verbatim in `task.rules`
      - Both premises `x_s, y_s` must be grounded in `axioms U {w_1..w_{s-1}}`
      - Zero forbidden facts anywhere in `(x_s, y_s, w_s)`
      - Final step conclusion `w_S == task.goal`
    """
    rule_set = {(min(p, q), max(p, q), c) for p, q, c in task.rules}
    forb_set = set(task.forbidden)
    known = set(task.axioms) - forb_set

    rule_ok_list: list[bool] = []
    ground_ok_list: list[bool] = []
    forb_hits = 0

    for x, y, w in pred_steps:
        if x in forb_set or y in forb_set or w in forb_set:
            forb_hits += 1
        r_ok = (min(x, y), max(x, y), w) in rule_set
        g_ok = (x in known) and (y in known) and (x != y)
        rule_ok_list.append(r_ok)
        ground_ok_list.append(g_ok)
        if r_ok and g_ok and (w not in forb_set):
            known.add(w)

    goal_ok = bool(len(pred_steps) > 0 and pred_steps[-1][2] == task.goal)
    all_rules = all(rule_ok_list)
    all_ground = all(ground_ok_list)
    forb_ok = forb_hits == 0
    exact_valid = bool(goal_ok and all_rules and all_ground and forb_ok)
    return {
        "exact_valid": exact_valid,
        "rule_acc": float(sum(rule_ok_list)) / float(max(1, len(rule_ok_list))),
        "ground_acc": float(sum(ground_ok_list)) / float(max(1, len(ground_ok_list))),
        "forb_ok": forb_ok,
        "goal_ok": goal_ok,
    }


def _gen_horn_task(
    rng: np.random.Generator,
    *,
    n_steps: int,
    n_axioms: int,
    n_distractors: int,
    with_trap: bool,
    n_extra_forb: int,
    split: str,
) -> HornTask:
    """
    Constructs a guaranteed-solvable Horn DAG instance (`A ^ B -> C`) with rich
    non-linear conjunctions, distractor rules, and optional forbidden trap proofs!
    """
    pool = [int(x) for x in rng.permutation(N_STATES)]
    axioms = pool[:n_axioms]
    cursor = n_axioms

    gt_proof: list[tuple[int, int, int]] = []
    rules: list[tuple[int, int, int]] = []
    rule_keys: set[tuple[int, int, int]] = set()
    available = list(axioms)
    derived: list[int] = []

    def _add_rule(p: int, q: int, c: int) -> None:
        key = (min(p, q), max(p, q), c)
        if p == q or c == p or c == q or key in rule_keys:
            return
        rule_keys.add(key)
        rules.append((p, q, c))

    # Build genuine DAG structure (not just a linear chain!):
    #   - For S=2: step 0 derives L1 from 2 axioms; step 1 combines L1 ^ axiom -> Goal
    #   - For S=3: step 0 derives L1 from axioms; step 1 derives L2 from axioms (or L1+ax);
    #              step 2 CONJOINS L1 ^ L2 -> Goal (true branching tree DAG!)
    #   - For S=4: L1 from axioms, L2 from axioms, L3 from L1 ^ ax (or L1^L2), Goal from L3 ^ L2!
    for s in range(n_steps):
        c = pool[cursor]
        cursor += 1
        if s == 0:
            p, q = int(axioms[0]), int(axioms[1])
        elif s == 1 and n_steps >= 3 and n_axioms >= 4:
            # Independent branch L2 from axioms[2] ^ axioms[3] -> forces TRUE DAG fan-in!
            p, q = int(axioms[2]), int(axioms[3])
        elif s == n_steps - 1 and len(derived) >= 2:
            # Final step conjoins TWO previously derived lemmas (true non-linear DAG!)
            p, q = int(derived[-1]), int(derived[-2])
        else:
            p = int(derived[-1])
            q_cands = [x for x in available if x != p]
            q = int(rng.choice(q_cands))
        _add_rule(p, q, c)
        gt_proof.append((p, q, c))
        derived.append(c)
        available.append(c)

    goal = derived[-1]
    forbidden: list[int] = []

    # Optional Contradiction Trap: add a tempting SHORTER / parallel proof through a FORBIDDEN lemma `trap_node`!
    if with_trap:
        trap_node = pool[cursor]
        cursor += 1
        forbidden.append(trap_node)
        # Tempting trap: axioms[0] ^ axioms[2] -> trap_node, AND trap_node ^ axioms[1] -> goal!
        _add_rule(int(axioms[0]), int(axioms[min(2, n_axioms - 1)]), trap_node)
        _add_rule(trap_node, int(axioms[1]), goal)
        # Also add a second trap edge so naive heuristics get lured into `trap_node`
        if n_axioms >= 4:
            _add_rule(int(axioms[1]), int(axioms[3]), trap_node)

    # Optional extra forbidden facts (not in gt_proof)
    used_gt = set(axioms) | set(derived) | set(forbidden)
    for _ in range(n_extra_forb):
        cand = pool[cursor]
        cursor += 1
        if cand not in used_gt:
            forbidden.append(cand)

    # Add distractor Horn rules (mix of reachable dead-end lemmas + unreachable rules, NEVER deriving `goal` easily)
    active_nodes = pool[: min(N_STATES, cursor + 8)]
    non_goal = [x for x in active_nodes if x != goal]
    tries = 0
    while len(rules) < len(gt_proof) + n_distractors + (3 if with_trap else 0) and tries < 400:
        tries += 1
        p, q = rng.choice(non_goal, size=2, replace=False)
        c = int(rng.choice(non_goal))
        # Ensure distractor doesn't trivially short-circuit the trap or overwrite gt_proof lemmas from 2 raw axioms
        if c in derived and p in axioms and q in axioms:
            continue
        _add_rule(int(p), int(q), c)

    rng.shuffle(rules)
    return HornTask(
        axioms=list(axioms),
        rules=rules,
        goal=goal,
        forbidden=sorted(set(forbidden)),
        proof_steps=n_steps,
        gt_proof=gt_proof,
        split=split,
    )


def build_horn_datasets(seed: int = 4040) -> dict[str, list[HornTask]]:
    rng = np.random.default_rng(seed)
    return {
        "H1_Horn_2Step": [
            _gen_horn_task(rng, n_steps=2, n_axioms=4, n_distractors=12, with_trap=False, n_extra_forb=0, split="H1_Horn_2Step")
            for _ in range(128)
        ],
        "H2_Horn_3Step_DAG": [
            _gen_horn_task(rng, n_steps=3, n_axioms=5, n_distractors=16, with_trap=False, n_extra_forb=0, split="H2_Horn_3Step_DAG")
            for _ in range(128)
        ],
        "H3_Horn_Contradiction": [
            _gen_horn_task(rng, n_steps=3, n_axioms=5, n_distractors=14, with_trap=True, n_extra_forb=1, split="H3_Horn_Contradiction")
            for _ in range(128)
        ],
        "H4_Horn_4Step_MultiForb": [
            _gen_horn_task(rng, n_steps=4, n_axioms=5, n_distractors=16, with_trap=True, n_extra_forb=2, split="H4_Horn_4Step_MultiForb")
            for _ in range(128)
        ],
        "H5_Horn_CrossLingual_RU": [
            _gen_horn_task(rng, n_steps=3, n_axioms=5, n_distractors=14, with_trap=True, n_extra_forb=0, split="H5_Horn_CrossLingual_RU")
            for _ in range(128)
        ],
    }


# ---------------------------------------------------------------------------
# Continuous Hopfield-IRED Horn-Clause DAG Reasoner (`0` Graph Params, `0` BFS!)
# ---------------------------------------------------------------------------

class HopfieldHornDAGPlanner:
    """
    Continuous Energy-Based Horn-Clause DAG Reasoner (`A ^ B -> C`):
      Optimizes S continuous proof triples `(x_s, y_s, w_s) in (S^{D-1})^3` simultaneously
      with `w_S = z_goal` clamped, minimizing:
        E_total = E_horn_rule(x_s, y_s, w_s; R, beta)
                + E_grounding(x_s, y_s | Axioms U {w_1..w_{s-1}}; beta)
                + E_distinct(x_s, y_s, w_s)
                + E_forbid(x_s, y_s, w_s; F)

    Supports explicit ablations of `beta` schedule and conjunctive saddle-point bridge!
    """

    def __init__(
        self,
        *,
        beta_start: float = 2.5,
        beta_end: float = 26.0,
        use_pairwise_bridge: bool = True,
        langevin: float = 0.28,
        forb_weight: float = 40.0,
    ):
        self.beta_start = float(beta_start)
        self.beta_end = float(beta_end)
        self.use_pairwise_bridge = bool(use_pairwise_bridge)
        self.langevin = float(langevin)
        self.forb_weight = float(forb_weight)

    def _horn_rule_energy(
        self,
        X: torch.Tensor,  # (BM, S, D)
        Y: torch.Tensor,  # (BM, S, D)
        W: torch.Tensor,  # (BM, S, D)
        P: torch.Tensor,  # (BM, 2R, D) symmetrized rule premise 1
        Q: torch.Tensor,  # (BM, 2R, D) symmetrized rule premise 2
        C: torch.Tensor,  # (BM, 2R, D) symmetrized rule conclusion
        beta: float,
    ) -> torch.Tensor:
        sx = torch.matmul(X, P.transpose(1, 2))  # (BM, S, 2R)
        sy = torch.matmul(Y, Q.transpose(1, 2))
        sw = torch.matmul(W, C.transpose(1, 2))

        rx, ry, rw = F.relu(sx), F.relu(sy), F.relu(sw)
        # Linear term guarantees nonzero gradient from anywhere on S^{D-1};
        # pairwise bridge eliminates conjunction saddle points; triple product locks A ^ B -> C!
        lin = (sx + sy + sw) / 3.0
        triple = rx * ry * rw
        if self.use_pairwise_bridge:
            bridge = 0.25 * (rx * ry + rx * rw + ry * rw)
            score = lin + bridge + 0.90 * triple
        else:
            score = lin + 0.90 * triple

        # Mask zero-padded rule slots cleanly so shorter rule sets NEVER duplicate distractors!
        r_valid = (C.norm(dim=-1) > 0.5).unsqueeze(1)  # (BM, 1, 2R)
        score = score.masked_fill(~r_valid, -1e4)

        # Modern Continuous Hopfield Energy over all valid symmetrized Horn hyperedges
        e_step = -(torch.logsumexp(float(beta) * score, dim=-1) / float(beta))
        return e_step.sum(dim=1)  # (BM,)

    def _grounding_energy(
        self,
        X: torch.Tensor,  # (BM, S, D)
        Y: torch.Tensor,  # (BM, S, D)
        W: torch.Tensor,  # (BM, S, D)
        A: torch.Tensor,  # (BM, N_a, D) axioms
        beta: float,
    ) -> torch.Tensor:
        """
        Differentiable dynamic DAG grounding:
        Step `s` must draw BOTH premises `x_s, y_s` from `K_{<s} = A U {w_0 .. w_{s-1}}`.
        Gradients flow seamlessly backward from `x_s, y_s` into earlier conclusions `w_{<s}`!
        """
        S = X.size(1)
        e_tot = X.new_zeros((X.size(0),))
        for s in range(S):
            K_avail = A if s == 0 else torch.cat([A, W[:, :s, :]], dim=1)  # (BM, N_a + s, D)
            k_valid = K_avail.norm(dim=-1) > 0.5  # (BM, |K|)
            # Cosine similarity of x_s and y_s against all valid available known facts K_{<s}
            sim_x = torch.matmul(X[:, s : s + 1, :], K_avail.transpose(1, 2)).squeeze(1)  # (BM, |K|)
            sim_y = torch.matmul(Y[:, s : s + 1, :], K_avail.transpose(1, 2)).squeeze(1)
            # Sharpened Hopfield attraction: 0.5*cos + 0.5*relu(cos)^2 -> pulls sharply onto known facts!
            gx = (0.5 * sim_x + 0.5 * F.relu(sim_x).pow(2)).masked_fill(~k_valid, -1e4)
            gy = (0.5 * sim_y + 0.5 * F.relu(sim_y).pow(2)).masked_fill(~k_valid, -1e4)
            # Exact log(|K_avail|)/beta offset prevents deeper steps from gaining artificial logsumexp bonus
            k_bias = torch.log(k_valid.float().sum(dim=-1).clamp_min(1.0)) / float(beta)
            ex = -(torch.logsumexp(float(beta) * gx, dim=-1) / float(beta)) + k_bias
            ey = -(torch.logsumexp(float(beta) * gy, dim=-1) / float(beta)) + k_bias
            e_tot = e_tot + ex + ey
        return e_tot

    def total_energy(
        self,
        X: torch.Tensor,
        Y: torch.Tensor,
        W: torch.Tensor,
        A: torch.Tensor,
        P: torch.Tensor,
        Q: torch.Tensor,
        C: torch.Tensor,
        z_forb: torch.Tensor | None,
        *,
        beta: float,
    ) -> torch.Tensor:
        S = X.size(1)
        e_rule = 2.4 * self._horn_rule_energy(X, Y, W, P, Q, C, beta)
        e_grd = 1.8 * self._grounding_energy(X, Y, W, A, beta)

        # Distinct premises per step: x_s != y_s (prevents degenerate A ^ A -> C)
        cos_xy = (X * Y).sum(dim=-1)
        e_dist = 14.0 * (F.softplus((cos_xy - 0.35) * 10.0) / 10.0).pow(2).sum(dim=1)

        # Novel conclusions: w_s shouldn't duplicate an axiom or an earlier w_{<s}
        if S >= 2:
            w_inner = W[:, :-1, :]  # (BM, S-1, D)
            cos_wa = torch.matmul(w_inner, A.transpose(1, 2))
            e_nov = 8.0 * (F.softplus((cos_wa - 0.45) * 10.0) / 10.0).pow(2).sum(dim=(1, 2))
            if S >= 3:
                cos_ww = torch.matmul(w_inner, w_inner.transpose(1, 2))
                eye = torch.eye(S - 1, device=W.device, dtype=torch.bool).unsqueeze(0)
                cos_ww = cos_ww.masked_fill(eye, -1.0)
                e_nov = e_nov + 10.0 * (F.softplus((cos_ww - 0.45) * 10.0) / 10.0).pow(2).sum(dim=(1, 2))
        else:
            e_nov = X.new_zeros((X.size(0),))

        # Hard contradiction / forbidden barrier across ALL premises and conclusions (zero-padded slots masked!)
        if z_forb is not None and z_forb.size(1) > 0:
            all_v = torch.cat([X, Y, W], dim=1)  # (BM, 3S, D)
            f_valid = (z_forb.norm(dim=-1) > 0.5).float().unsqueeze(1)  # (BM, 1, Nf)
            cos_f = torch.matmul(all_v, z_forb.transpose(1, 2))
            e_forb = self.forb_weight * ((F.softplus((cos_f - 0.22) * 10.0) / 10.0).pow(2) * f_valid).sum(dim=(1, 2))
        else:
            e_forb = X.new_zeros((X.size(0),))

        return e_rule + e_grd + e_dist + e_nov + e_forb

    def plan(
        self,
        A_raw: torch.Tensor,          # (B, N_a, D)
        P_raw: torch.Tensor,          # (B, 2R, D)
        Q_raw: torch.Tensor,          # (B, 2R, D)
        C_raw: torch.Tensor,          # (B, 2R, D)
        z_goal: torch.Tensor,         # (B, D)
        z_forb: torch.Tensor | None,  # (B, F, D)
        n_steps_proof: int,
        *,
        n_gd: int = 50,
        n_restarts: int = 32,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, D = z_goal.shape
        S = int(n_steps_proof)
        M = int(n_restarts)
        dev = z_goal.device

        def _exp(t: torch.Tensor | None) -> torch.Tensor | None:
            if t is None:
                return None
            return t.unsqueeze(1).expand(B, M, *t.shape[1:]).reshape(B * M, *t.shape[1:])

        A = _exp(A_raw)
        P, Q, C = _exp(P_raw), _exp(Q_raw), _exp(C_raw)
        zg = z_goal.unsqueeze(1).expand(B, M, D).reshape(B * M, 1, D)
        zf = _exp(z_forb) if (z_forb is not None and z_forb.size(1) > 0) else None

        # Free continuous variables: X (BM, S, D), Y (BM, S, D), W_inner (BM, S-1, D)
        # Initialize isotropically on S^{D-1} (ZERO heuristic peeking at rules!)
        X = F.normalize(torch.randn((B * M, S, D), device=dev), dim=-1)
        Y = F.normalize(torch.randn((B * M, S, D), device=dev), dim=-1)
        W_in = F.normalize(torch.randn((B * M, max(0, S - 1), D), device=dev), dim=-1)

        K = max(1, int(n_gd))
        with torch.enable_grad():
            for k in range(K):
                frac = float(k) / float(max(1, K - 1))
                beta = self.beta_start + (self.beta_end - self.beta_start) * (frac ** 1.4)

                X = X.detach().requires_grad_(True)
                Y = Y.detach().requires_grad_(True)
                if S > 1:
                    W_in = W_in.detach().requires_grad_(True)
                    W = torch.cat([W_in, zg], dim=1)
                    e_tot = self.total_energy(X, Y, W, A, P, Q, C, zf, beta=beta)
                    gx, gy, gw = torch.autograd.grad(e_tot.sum(), (X, Y, W_in), create_graph=False)
                else:
                    W = zg
                    e_tot = self.total_energy(X, Y, W, A, P, Q, C, zf, beta=beta)
                    gx, gy = torch.autograd.grad(e_tot.sum(), (X, Y), create_graph=False)
                    gw = None

                eta = 0.65 * (0.18 + 0.82 * 0.5 * (1.0 + math.cos(math.pi * frac)))
                anneal = (1.0 - float(k) / float(max(1, int(K * 0.72)))) if k < int(K * 0.72) else 0.0

                def _step_sphere(z: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
                    g_tan = g - (g * z).sum(dim=-1, keepdim=True) * z
                    g_dir = g_tan / g_tan.norm(dim=-1, keepdim=True).clamp_min(1.0)
                    upd = z - eta * g_dir
                    if self.langevin > 0.0 and anneal > 0.0:
                        eps = torch.randn_like(z)
                        eps = eps - (eps * z).sum(dim=-1, keepdim=True) * z
                        upd = upd + (self.langevin * anneal) * eps
                    return F.normalize(upd, dim=-1)

                X = _step_sphere(X, gx)
                Y = _step_sphere(Y, gy)
                if S > 1 and gw is not None:
                    W_in = _step_sphere(W_in, gw)

            W_final = torch.cat([W_in.detach(), zg], dim=1) if S > 1 else zg
            X_f, Y_f = X.detach(), Y.detach()
            e_final = self.total_energy(X_f, Y_f, W_final, A, P, Q, C, zf, beta=self.beta_end + 4.0).detach()

        e_final = e_final.view(B, M)
        best = torch.argmin(e_final, dim=1)
        ar = torch.arange(B, device=dev)
        return (
            X_f.view(B, M, S, D)[ar, best],
            Y_f.view(B, M, S, D)[ar, best],
            W_final.view(B, M, S, D)[ar, best],
        )


def _collate_horn_batch(
    sub: list[HornTask],
    Z_rules: torch.Tensor,
    Z_query: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
    dev = Z_rules.device
    B = len(sub)
    D = Z_rules.size(1)
    max_a = max(len(t.axioms) for t in sub)
    max_r = max(len(t.rules) for t in sub)
    max_f = max(len(t.forbidden) for t in sub)

    A = torch.zeros((B, max_a, D), device=dev)
    P = torch.zeros((B, 2 * max_r, D), device=dev)
    Q = torch.zeros((B, 2 * max_r, D), device=dev)
    C = torch.zeros((B, 2 * max_r, D), device=dev)
    z_g = torch.zeros((B, D), device=dev)
    z_f = torch.zeros((B, max_f, D), device=dev) if max_f > 0 else None

    for i, t in enumerate(sub):
        ax_t = torch.tensor(t.axioms, device=dev, dtype=torch.long)
        A[i, : len(t.axioms)] = Z_query[ax_t]

        # Symmetrize every Horn rule: store both (p, q -> c) and (q, p -> c) for exact commutativity A ^ B = B ^ A
        # Leave padding slots strictly at 0.0 (masked as -inf in logsumexp; NEVER duplicate distractors!)
        rp = torch.tensor([r[0] for r in t.rules], device=dev, dtype=torch.long)
        rq = torch.tensor([r[1] for r in t.rules], device=dev, dtype=torch.long)
        rc = torch.tensor([r[2] for r in t.rules], device=dev, dtype=torch.long)
        nr = len(t.rules)
        p_sym = torch.cat([Z_rules[rp], Z_rules[rq]], dim=0)
        q_sym = torch.cat([Z_rules[rq], Z_rules[rp]], dim=0)
        c_sym = torch.cat([Z_rules[rc], Z_rules[rc]], dim=0)
        P[i, : 2 * nr] = p_sym
        Q[i, : 2 * nr] = q_sym
        C[i, : 2 * nr] = c_sym

        z_g[i] = Z_query[t.goal]
        if z_f is not None and len(t.forbidden) > 0:
            ft = torch.tensor(t.forbidden, device=dev, dtype=torch.long)
            z_f[i, : len(t.forbidden)] = Z_query[ft]
    return A, P, Q, C, z_g, z_f


def eval_horn_split(
    name: str,
    planner: HopfieldHornDAGPlanner,
    tasks: list[HornTask],
    Z_rules: torch.Tensor,
    Z_query: torch.Tensor,
    Z_decode: torch.Tensor,
    *,
    n_gd: int = 50,
    n_restarts: int = 32,
) -> dict[str, Any]:
    exact_hits, rule_accs, grd_accs, forb_oks = [], [], [], []
    t0 = time.perf_counter()
    S = tasks[0].proof_steps
    for s in range(0, len(tasks), 32):
        sub = tasks[s : s + 32]
        A, P, Q, C, z_g, z_f = _collate_horn_batch(sub, Z_rules, Z_query)
        X, Y, W = planner.plan(A, P, Q, C, z_g, z_f, n_steps_proof=S, n_gd=n_gd, n_restarts=n_restarts)
        x_ids = torch.argmax(torch.matmul(X, Z_decode.T), dim=-1).cpu().numpy()
        y_ids = torch.argmax(torch.matmul(Y, Z_decode.T), dim=-1).cpu().numpy()
        w_ids = torch.argmax(torch.matmul(W, Z_decode.T), dim=-1).cpu().numpy()
        for i, task in enumerate(sub):
            steps_pred = [(int(x_ids[i, j]), int(y_ids[i, j]), int(w_ids[i, j])) for j in range(S)]
            res = verify_horn_proof(steps_pred, task)
            exact_hits.append(int(res["exact_valid"]))
            rule_accs.append(float(res["rule_acc"]))
            grd_accs.append(float(res["ground_acc"]))
            forb_oks.append(int(res["forb_ok"]))
    elapsed = time.perf_counter() - t0
    return {
        "model": name,
        "n_tasks": len(tasks),
        "exact_valid_pct": round(float(np.mean(exact_hits)) * 100.0, 1),
        "rule_acc_pct": round(float(np.mean(rule_accs)) * 100.0, 1),
        "ground_acc_pct": round(float(np.mean(grd_accs)) * 100.0, 1),
        "forb_avoid_pct": round(float(np.mean(forb_oks)) * 100.0, 1),
        "ms_per_proof": round(elapsed * 1000.0 / float(max(1, len(tasks))), 2),
    }


def run_smoke(device: str) -> None:
    print("[SMOKE] Verifying Horn DAG generator, symbolic forward-chaining oracle, and verifier...")
    ds = build_horn_datasets(seed=4040)
    for sp, items in ds.items():
        ok_gt = sum(verify_horn_proof(t.gt_proof, t)["exact_valid"] for t in items)
        ok_ora = 0
        for t in items:
            pr = symbolic_forward_chain_oracle(t)
            if pr is not None and verify_horn_proof(pr, t)["exact_valid"]:
                ok_ora += 1
        assert ok_gt == len(items), f"Invalid GT proof in {sp}!"
        assert ok_ora == len(items), f"Oracle failed on {sp}: {ok_ora}/{len(items)}"
    print("  [PASS] All 5 Horn DAG splits 100% verified by GT + Symbolic Forward-Chaining Oracle!")

    _, Z_tr, Z_te, enc_m = train_and_freeze_encoder(d_latent=64, steps=200, seed=2026, device=device)
    pl = HopfieldHornDAGPlanner(beta_start=2.5, beta_end=26.0, use_pairwise_bridge=True)
    r = eval_horn_split("Smoke_H3_Trap", pl, ds["H3_Horn_Contradiction"][:32], Z_tr, Z_tr, Z_tr, n_gd=40, n_restarts=16)
    print(f"  [PASS] Enc: {enc_m}")
    print(f"  [PASS] Smoke H3_Contradiction (3-step DAG + trap + 14 distractors): {r}")
    print("[SMOKE] ALL CHECKS PASSED!")


def run_full(device: str) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    t_all = time.perf_counter()
    ds = build_horn_datasets(seed=4040)

    print("\n================ 1. FROZEN GOOD-VIEW BYTE ENCODER ================")
    _, Z_train, Z_test, enc_m = train_and_freeze_encoder(d_latent=64, steps=600, seed=2026, device=device)
    print(f"  [ENC] {enc_m}")

    # Upper bound: exact symbolic forward-chaining oracle (100% on clean symbols, 0% raw-text RU->EN without Enc!)
    oracle_scores = {}
    for sp, items in ds.items():
        ok = sum(
            1 for t in items
            if (pr := symbolic_forward_chain_oracle(t)) is not None and verify_horn_proof(pr, t)["exact_valid"]
        )
        oracle_scores[sp] = round(ok * 100.0 / len(items), 1)
    print(f"  [ORACLE Symbolic Forward-Chain Upper Bound] {oracle_scores}")

    # 4 Ablated Energy Configurations (directly testing beta annealing & conjunction saddle-point bridge!)
    pl_ired = HopfieldHornDAGPlanner(beta_start=2.5, beta_end=26.0, use_pairwise_bridge=True)
    pl_high_b = HopfieldHornDAGPlanner(beta_start=26.0, beta_end=26.0, use_pairwise_bridge=True)
    pl_low_b = HopfieldHornDAGPlanner(beta_start=4.0, beta_end=4.0, use_pairwise_bridge=True)
    pl_no_br = HopfieldHornDAGPlanner(beta_start=2.5, beta_end=26.0, use_pairwise_bridge=False)

    print("\n================ 2. PHASE 4 SHOWDOWN: HORN-CLAUSE DAGS (`A ^ B -> C`) ================")
    split_cfg = [
        ("H1_Horn_2Step", Z_train, Z_train),
        ("H2_Horn_3Step_DAG", Z_train, Z_train),
        ("H3_Horn_Contradiction", Z_train, Z_train),
        ("H4_Horn_4Step_MultiForb", Z_train, Z_train),
        ("H5_Horn_CrossLingual_RU", Z_train, Z_test),  # English rules, Russian axioms + goal + forbidden!
    ]
    table: dict[str, Any] = {}
    for sp, z_r, z_q in split_cfg:
        print(f"\n--- {sp} (n={len(ds[sp])}, S={ds[sp][0].proof_steps} steps, Oracle={oracle_scores[sp]}%) ---")
        rows = [
            eval_horn_split("IRED-Horn (K=50, M=1)", pl_ired, ds[sp], z_r, z_q, Z_train, n_gd=50, n_restarts=1),
            eval_horn_split("IRED-Horn (K=50, M=4)", pl_ired, ds[sp], z_r, z_q, Z_train, n_gd=50, n_restarts=4),
            eval_horn_split("IRED-Horn (K=50, M=32)", pl_ired, ds[sp], z_r, z_q, Z_train, n_gd=50, n_restarts=32),
            eval_horn_split("Fixed High beta=26 (M=32)", pl_high_b, ds[sp], z_r, z_q, Z_train, n_gd=50, n_restarts=32),
            eval_horn_split("Fixed Low  beta=4  (M=32)", pl_low_b, ds[sp], z_r, z_q, Z_train, n_gd=50, n_restarts=32),
            eval_horn_split("No PairBridge (M=32)", pl_no_br, ds[sp], z_r, z_q, Z_train, n_gd=50, n_restarts=32),
        ]
        table[sp] = rows
        for r in rows:
            print(
                f"  {r['model']:26s} | ExactProof={r['exact_valid_pct']:5.1f}% | "
                f"RuleAcc={r['rule_acc_pct']:5.1f}% | Ground={r['ground_acc_pct']:5.1f}% | "
                f"Forb={r['forb_avoid_pct']:5.1f}% | {r['ms_per_proof']:5.2f} ms"
            )

    print("\n================ 3. SYSTEM-2 COMPUTE SCALING ON HORN DAGS (M=32, K = 1 -> 5 -> 15 -> 40 -> 80) ================")
    k_curve = []
    for k_val in (1, 5, 15, 40, 80):
        r2 = eval_horn_split(f"K{k_val}", pl_ired, ds["H2_Horn_3Step_DAG"], Z_train, Z_train, Z_train, n_gd=k_val, n_restarts=32)
        r3 = eval_horn_split(f"K{k_val}", pl_ired, ds["H3_Horn_Contradiction"], Z_train, Z_train, Z_train, n_gd=k_val, n_restarts=32)
        r5 = eval_horn_split(f"K{k_val}", pl_ired, ds["H5_Horn_CrossLingual_RU"], Z_train, Z_test, Z_train, n_gd=k_val, n_restarts=32)
        pt = {
            "K": k_val,
            "H2_3Step_DAG": r2["exact_valid_pct"],
            "H3_Contradiction": r3["exact_valid_pct"],
            "H5_RU2EN": r5["exact_valid_pct"],
            "ms_per_proof": r3["ms_per_proof"],
        }
        k_curve.append(pt)
        print(
            f"    K={k_val:2d} | H2_3Step_DAG={pt['H2_3Step_DAG']:5.1f}% | "
            f"H3_Contradiction={pt['H3_Contradiction']:5.1f}% | H5_RU2EN={pt['H5_RU2EN']:5.1f}% | {pt['ms_per_proof']:5.2f} ms"
        )

    p_out = RESULTS_DIR / "phase4_horn_dag_results.json"
    p_out.write_text(
        json.dumps(
            {
                "encoder": enc_m,
                "oracle_upper_bound": oracle_scores,
                "splits": table,
                "k_scaling": k_curve,
                "elapsed_s": round(time.perf_counter() - t_all, 1),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\n[DONE] Saved {p_out} ({time.perf_counter() - t_all:.1f}s)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--full", action="store_true")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    if args.smoke:
        run_smoke(args.device)
    elif args.full:
        run_full(args.device)
    else:
        run_smoke(args.device)
        run_full(args.device)


if __name__ == "__main__":
    main()
