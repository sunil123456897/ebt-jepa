"""
Soft VSA Cosine Forward-Chaining & Continuous Hopfield-IRED Horn-DAG Planners (`ebt_jepa/hopfield_dag.py`):

Primary System-2 backend (`solve_single_goal_cosine_fc`):
  - Pure vector-cosine Horn-clause forward-chaining on `S^{D-1}` over Bochner/FHRR embeddings
    (`0` learned graph parameters, `0` gradient steps, `<2 ms/task`) with full DAG proof tracing
    and forbidden-state barriers.
  - Via Negativa ablation on `ProofWriter-510` proved that removing Riemannian GD improves
    both latency (~60x faster) and accuracy (`1.5B: 68.0% vs 67.1%`, `3B: 72.7% vs 72.5%`).

Optional research/ablation backend (`HopfieldHornDAGPlanner` + `solve_single_goal_auto_depth`):
  - Riemannian gradient descent on `(S^{D-1})^3` with symmetrized Horn hyperedges, pairwise
    saddle-killing bridge, zero-padded rule/axiom/forbidden masking, and iterative commit-cycles.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class HornProblem:
    axioms: list[int]
    rules: list[tuple[int, int, int]]
    goal: int
    forbidden: list[int] = ()  # type: ignore[assignment]


class HopfieldHornDAGPlanner:
    """
    Continuous Energy-Based Horn-Clause DAG Reasoner (`A ^ B -> C`):
      Optimizes S continuous proof triples `(x_s, y_s, w_s) in (S^{D-1})^3` simultaneously
      with `w_S = z_goal` clamped, minimizing:
        E_total = 2.4 * E_horn_rule(x_s, y_s, w_s; R, beta)
                + 1.8 * E_grounding(x_s, y_s | Axioms U {w_1..w_{s-1}}; beta)
                + E_distinct(x_s, y_s)
                + E_novel(w_{<S})
                + E_forbid(x_s, y_s, w_s; F)
    """

    def __init__(
        self,
        *,
        beta_start: float = 4.0,
        beta_end: float = 4.0,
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
        X: torch.Tensor,
        Y: torch.Tensor,
        W: torch.Tensor,
        P: torch.Tensor,
        Q: torch.Tensor,
        C: torch.Tensor,
        beta: float,
    ) -> torch.Tensor:
        sx = torch.matmul(X, P.transpose(1, 2))
        sy = torch.matmul(Y, Q.transpose(1, 2))
        sw = torch.matmul(W, C.transpose(1, 2))

        rx, ry, rw = F.relu(sx), F.relu(sy), F.relu(sw)
        lin = (sx + sy + sw) / 3.0
        triple = rx * ry * rw
        if self.use_pairwise_bridge:
            bridge = 0.25 * (rx * ry + rx * rw + ry * rw)
            score = lin + bridge + 0.90 * triple
        else:
            score = lin + 0.90 * triple

        r_valid = (C.norm(dim=-1) > 0.5).unsqueeze(1)
        score = score.masked_fill(~r_valid, -1e4)
        e_step = -(torch.logsumexp(float(beta) * score, dim=-1) / float(beta))
        return e_step.sum(dim=1)

    def _grounding_energy(
        self,
        X: torch.Tensor,
        Y: torch.Tensor,
        W: torch.Tensor,
        A: torch.Tensor,
        beta: float,
    ) -> torch.Tensor:
        S = X.size(1)
        e_tot = X.new_zeros((X.size(0),))
        for s in range(S):
            K_avail = A if s == 0 else torch.cat([A, W[:, :s, :]], dim=1)
            k_valid = K_avail.norm(dim=-1) > 0.5
            sim_x = torch.matmul(X[:, s : s + 1, :], K_avail.transpose(1, 2)).squeeze(1)
            sim_y = torch.matmul(Y[:, s : s + 1, :], K_avail.transpose(1, 2)).squeeze(1)
            gx = (0.5 * sim_x + 0.5 * F.relu(sim_x).pow(2)).masked_fill(~k_valid, -1e4)
            gy = (0.5 * sim_y + 0.5 * F.relu(sim_y).pow(2)).masked_fill(~k_valid, -1e4)
            ex = -(torch.logsumexp(float(beta) * gx, dim=-1) / float(beta))
            ey = -(torch.logsumexp(float(beta) * gy, dim=-1) / float(beta))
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

        cos_xy = (X * Y).sum(dim=-1)
        e_dist = 14.0 * (F.softplus((cos_xy - 0.35) * 10.0) / 10.0).pow(2).sum(dim=1)

        if S >= 2:
            w_inner = W[:, :-1, :]
            cos_wa = torch.matmul(w_inner, A.transpose(1, 2))
            e_nov = 8.0 * (F.softplus((cos_wa - 0.45) * 10.0) / 10.0).pow(2).sum(dim=(1, 2))
            if S >= 3:
                cos_ww = torch.matmul(w_inner, w_inner.transpose(1, 2))
                eye = torch.eye(S - 1, device=W.device, dtype=torch.bool).unsqueeze(0)
                cos_ww = cos_ww.masked_fill(eye, -1.0)
                e_nov = e_nov + 10.0 * (F.softplus((cos_ww - 0.45) * 10.0) / 10.0).pow(2).sum(dim=(1, 2))
        else:
            e_nov = X.new_zeros((X.size(0),))

        if z_forb is not None and z_forb.size(1) > 0:
            all_v = torch.cat([X, Y, W], dim=1)
            f_valid = (z_forb.norm(dim=-1) > 0.5).float().unsqueeze(1)
            cos_f = torch.matmul(all_v, z_forb.transpose(1, 2))
            e_forb = self.forb_weight * ((F.softplus((cos_f - 0.22) * 10.0) / 10.0).pow(2) * f_valid).sum(dim=(1, 2))
        else:
            e_forb = X.new_zeros((X.size(0),))

        return e_rule + e_grd + e_dist + e_nov + e_forb

    def plan(
        self,
        A_b: torch.Tensor,
        P_b: torch.Tensor,
        Q_b: torch.Tensor,
        C_b: torch.Tensor,
        z_goal_b: torch.Tensor,
        z_forb_b: torch.Tensor | None,
        *,
        n_steps_proof: int,
        n_gd: int = 55,
        n_restarts: int = 24,
        seed: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        B, D = z_goal_b.shape
        M = int(n_restarts)
        S = int(n_steps_proof)
        K = int(n_gd)
        dev = z_goal_b.device
        gen = torch.Generator(device=dev).manual_seed(int(seed)) if seed is not None else None

        A = A_b.unsqueeze(1).expand(B, M, -1, D).reshape(B * M, -1, D)
        P = P_b.unsqueeze(1).expand(B, M, -1, D).reshape(B * M, -1, D)
        Q = Q_b.unsqueeze(1).expand(B, M, -1, D).reshape(B * M, -1, D)
        C = C_b.unsqueeze(1).expand(B, M, -1, D).reshape(B * M, -1, D)
        zg = z_goal_b.unsqueeze(1).expand(B, M, D).reshape(B * M, 1, D)
        zf = z_forb_b.unsqueeze(1).expand(B, M, -1, D).reshape(B * M, -1, D) if z_forb_b is not None else None

        X = F.normalize(torch.randn((B * M, S, D), device=dev, generator=gen), dim=-1)
        Y = F.normalize(torch.randn((B * M, S, D), device=dev, generator=gen), dim=-1)
        W_in = F.normalize(torch.randn((B * M, S - 1, D), device=dev, generator=gen), dim=-1) if S > 1 else None

        with torch.enable_grad():
            for k in range(K):
                frac = float(k) / float(max(1, K - 1))
                beta = self.beta_start * ((self.beta_end / self.beta_start) ** frac)
                X = X.detach().requires_grad_(True)
                Y = Y.detach().requires_grad_(True)
                if S > 1 and W_in is not None:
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

                def _step(z: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
                    g_tan = g - (g * z).sum(dim=-1, keepdim=True) * z
                    g_dir = g_tan / g_tan.norm(dim=-1, keepdim=True).clamp_min(1.0)
                    upd = z - eta * g_dir
                    if self.langevin > 0.0 and anneal > 0.0:
                        eps = torch.randn(z.shape, device=z.device, dtype=z.dtype, generator=gen)
                        eps = eps - (eps * z).sum(dim=-1, keepdim=True) * z
                        upd = upd + (self.langevin * anneal) * eps
                    return F.normalize(upd, dim=-1)

                X = _step(X, gx)
                Y = _step(Y, gy)
                if S > 1 and gw is not None:
                    W_in = _step(W_in, gw)

            W_final = torch.cat([W_in.detach(), zg], dim=1) if S > 1 and W_in is not None else zg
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


def collate_horn_problems(
    problems: list[HornProblem],
    Z_rules: torch.Tensor,
    Z_query: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
    dev = Z_rules.device
    B = len(problems)
    D = Z_rules.size(1)
    max_a = max(1, max(len(t.axioms) for t in problems))
    max_r = max(1, max(len(t.rules) for t in problems))
    max_f = max(len(t.forbidden) for t in problems)

    A = torch.zeros((B, max_a, D), device=dev)
    P = torch.zeros((B, 2 * max_r, D), device=dev)
    Q = torch.zeros((B, 2 * max_r, D), device=dev)
    C = torch.zeros((B, 2 * max_r, D), device=dev)
    zg = torch.zeros((B, D), device=dev)
    zf = torch.zeros((B, max_f, D), device=dev) if max_f > 0 else None

    for i, t in enumerate(problems):
        if t.axioms:
            ax_t = torch.tensor(t.axioms, device=dev, dtype=torch.long)
            A[i, : len(t.axioms)] = Z_query[ax_t]
        if t.rules:
            rp = torch.tensor([r[0] for r in t.rules], device=dev, dtype=torch.long)
            rq = torch.tensor([r[1] for r in t.rules], device=dev, dtype=torch.long)
            rc = torch.tensor([r[2] for r in t.rules], device=dev, dtype=torch.long)
            nr = len(t.rules)
            P[i, : 2 * nr] = torch.cat([Z_rules[rp], Z_rules[rq]], dim=0)
            Q[i, : 2 * nr] = torch.cat([Z_rules[rq], Z_rules[rp]], dim=0)
            C[i, : 2 * nr] = torch.cat([Z_rules[rc], Z_rules[rc]], dim=0)
        zg[i] = Z_query[t.goal]
        if zf is not None and len(t.forbidden) > 0:
            ft = torch.tensor(list(t.forbidden), device=dev, dtype=torch.long)
            zf[i, : len(t.forbidden)] = Z_query[ft]
    return A, P, Q, C, zg, zf


@torch.no_grad()
def _expand_continuous_lemmas_traced(
    Z: torch.Tensor,
    ax_ids: list[int],
    rules: list[tuple[int, int, int]],
    forb_ids: list[int],
    *,
    cos_threshold: float = 0.88,
    novel_threshold: float = 0.94,
    forb_threshold: float = 0.22,
) -> tuple[list[int], dict[int, tuple[int, int, int]]]:
    """
    One continuous vector-cosine lemma-commit wave returning `(new_ax_ids, new_parents)` where
    `new_parents[c_id] = (matched_ax_p, matched_ax_q, c_id)` enables full DAG proof tracing.
    """
    if not rules or not ax_ids:
        return list(ax_ids), {}
    dev = Z.device
    z_ax = Z[ax_ids]
    rp = torch.tensor([r[0] for r in rules], device=dev, dtype=torch.long)
    rq = torch.tensor([r[1] for r in rules], device=dev, dtype=torch.long)
    rc = torch.tensor([r[2] for r in rules], device=dev, dtype=torch.long)

    max_p = torch.matmul(Z[rp], z_ax.T).max(dim=-1)
    max_q = torch.matmul(Z[rq], z_ax.T).max(dim=-1)
    sim_c = torch.matmul(Z[rc], z_ax.T).max(dim=-1).values
    ok = (
        (max_p.values >= float(cos_threshold))
        & (max_q.values >= float(cos_threshold))
        & (sim_c < float(novel_threshold))
    )

    if forb_ids:
        z_f = Z[forb_ids]
        forb_hit = torch.matmul(Z[rc], z_f.T).max(dim=-1).values >= float(forb_threshold)
        ok = ok & (~forb_hit)

    new_ids = list(ax_ids)
    seen = set(ax_ids)
    new_parents: dict[int, tuple[int, int, int]] = {}
    idx_p_list = max_p.indices.cpu().tolist()
    idx_q_list = max_q.indices.cpu().tolist()
    for idx in torch.nonzero(ok, as_tuple=False).flatten().tolist():
        c_id = int(rules[idx][2])
        if c_id not in seen:
            seen.add(c_id)
            new_ids.append(c_id)
            new_parents[c_id] = (int(ax_ids[idx_p_list[idx]]), int(ax_ids[idx_q_list[idx]]), c_id)
    return new_ids, new_parents


@torch.no_grad()
def expand_continuous_lemmas(
    Z: torch.Tensor,
    ax_ids: list[int],
    rules: list[tuple[int, int, int]],
    forb_ids: list[int],
    *,
    cos_threshold: float = 0.88,
    novel_threshold: float = 0.94,
    forb_threshold: float = 0.22,
) -> list[int]:
    """
    One continuous vector-cosine lemma-commit wave (100% cosine on `S^{D-1}`, 0 symbolic
    string matching): commits conclusions `C_r` whose continuous premises `(P_r, Q_r)` both
    sit inside the proved attractor (`max_a cos >= cos_threshold`), are novel, and respect
    the forbidden barrier.
    """
    new_ids, _ = _expand_continuous_lemmas_traced(
        Z,
        ax_ids,
        rules,
        forb_ids,
        cos_threshold=cos_threshold,
        novel_threshold=novel_threshold,
        forb_threshold=forb_threshold,
    )
    return new_ids


def _reconstruct_proof_dag(
    target_id: int,
    parents: dict[int, tuple[int, int, int]],
) -> list[tuple[int, int, int]]:
    """Topologically orders the minimal Horn-DAG proof steps deriving `target_id` from axioms."""
    steps: list[tuple[int, int, int]] = []
    visited: set[int] = set()

    def _dfs(node: int) -> None:
        if node in visited:
            return
        visited.add(node)
        step = parents.get(node)
        if step is None:
            return
        px, py, pw = step
        _dfs(px)
        _dfs(py)
        steps.append((px, py, pw))

    _dfs(int(target_id))
    return steps


@torch.no_grad()
def solve_single_goal_cosine_fc(
    problem: HornProblem,
    Z: torch.Tensor,
    *,
    max_waves: int = 8,
    cos_threshold: float = 0.88,
    novel_threshold: float = 0.94,
    forb_threshold: float = 0.22,
    early_stop_cos: float = 0.96,
) -> dict[str, Any]:
    """
    Soft VSA Cosine Forward-Chaining solver (`0` GD steps, `<2 ms/task`) with exact DAG proof
    reconstruction and forbidden-state filtering.
    """
    forb_list = list(problem.forbidden)
    cur_ax = list(dict.fromkeys(problem.axioms))
    if forb_list and cur_ax:
        z_f = Z[forb_list]
        ax_f_hit = torch.matmul(Z[cur_ax], z_f.T).max(dim=-1).values >= float(forb_threshold)
        cur_ax = [aid for aid, hit in zip(cur_ax, ax_f_hit.cpu().tolist()) if not hit]

    parents: dict[int, tuple[int, int, int]] = {}
    depths: dict[int, int] = {aid: 0 for aid in cur_ax}
    waves_run = 0

    for wave in range(1, int(max_waves) + 1):
        if cur_ax:
            sims = torch.matmul(Z[problem.goal : problem.goal + 1], Z[cur_ax].T).squeeze(0)
            if float(sims.max().item()) >= float(early_stop_cos):
                break
        if not problem.rules or not cur_ax:
            break
        nxt_ax, new_parents = _expand_continuous_lemmas_traced(
            Z,
            cur_ax,
            problem.rules,
            forb_list,
            cos_threshold=cos_threshold,
            novel_threshold=novel_threshold,
            forb_threshold=forb_threshold,
        )
        if len(nxt_ax) == len(cur_ax):
            break
        waves_run = wave
        for cid, step in new_parents.items():
            parents[cid] = step
            depths[cid] = wave
        cur_ax = nxt_ax

    if not cur_ax:
        return {
            "energy_per_step": 0.0,
            "max_cos": 0.0,
            "depth": 0,
            "commit_waves": waves_run,
            "steps": [],
        }

    sims = torch.matmul(Z[problem.goal : problem.goal + 1], Z[cur_ax].T).squeeze(0)
    best_idx = int(torch.argmax(sims).item())
    best_cos = float(sims[best_idx].item())
    matched_id = int(cur_ax[best_idx])
    steps = _reconstruct_proof_dag(matched_id, parents)
    return {
        "energy_per_step": -9.95 * best_cos,
        "max_cos": best_cos,
        "depth": int(depths.get(matched_id, len(steps))),
        "commit_waves": waves_run,
        "steps": steps,
    }


@torch.no_grad()
def _cosine_closure_ids(
    Z: torch.Tensor,
    init_ax: list[int],
    rules: list[tuple[int, int, int]],
    forb_ids: list[int],
    *,
    disjunctions: list[tuple[int, ...]] | None = None,
    neg_map: dict[int, int] | None = None,
    sim_matrix: torch.Tensor | None = None,
    max_waves: int = 8,
    cos_threshold: float = 0.88,
    novel_threshold: float = 0.94,
    forb_threshold: float = 0.22,
) -> list[int]:
    """
    Fast Soft VSA closure with Horn firing + k-ary Disjunctive Unit Propagation.
    Accepts an optional precomputed CPU/GPU `sim_matrix = Z @ Z.T` to eliminate repeated
    `matmul` + CUDA sync overhead during multi-branch DPLL case-splitting (~20-30x faster!).
    """
    S_mat = sim_matrix if sim_matrix is not None else torch.matmul(Z, Z.T)
    cur_ax = list(dict.fromkeys(init_ax))
    if forb_ids and cur_ax:
        ax_f_hit = S_mat[cur_ax][:, forb_ids].max(dim=-1).values >= float(forb_threshold)
        cur_ax = [aid for aid, hit in zip(cur_ax, ax_f_hit.tolist()) if not hit]

    disjs = list(disjunctions or [])
    if rules:
        rp = torch.tensor([r[0] for r in rules], device=S_mat.device, dtype=torch.long)
        rq = torch.tensor([r[1] for r in rules], device=S_mat.device, dtype=torch.long)
        rc = torch.tensor([r[2] for r in rules], device=S_mat.device, dtype=torch.long)
        r_forb_hit = (
            S_mat[rc][:, forb_ids].max(dim=-1).values >= float(forb_threshold)
            if forb_ids
            else None
        )
    else:
        rp = rq = rc = r_forb_hit = None

    seen = set(cur_ax)
    cos_thr = float(cos_threshold)
    nov_thr = float(novel_threshold)
    f_thr = float(forb_threshold)

    for _ in range(int(max_waves)):
        prev_len = len(cur_ax)
        if not cur_ax:
            break
        # Precompute max similarity of EVERY atom in episode to the current proved set `cur_ax` (1 slice!)
        max_to_ax = S_mat[:, cur_ax].max(dim=-1).values

        # 1. Horn rule firing (vectorized lookup, 0 extra matmuls)
        if rp is not None and rq is not None and rc is not None:
            ok = (max_to_ax[rp] >= cos_thr) & (max_to_ax[rq] >= cos_thr) & (max_to_ax[rc] < nov_thr)
            if r_forb_hit is not None:
                ok = ok & (~r_forb_hit)
            for idx in torch.nonzero(ok, as_tuple=False).flatten().tolist():
                c_id = int(rules[idx][2])
                if c_id not in seen:
                    seen.add(c_id)
                    cur_ax.append(c_id)

        # 2. k-ary Disjunctive Unit Propagation & empty-clause conflict detection
        if disjs and neg_map:
            if len(cur_ax) != prev_len:
                max_to_ax = S_mat[:, cur_ax].max(dim=-1).values
            max_vals = max_to_ax.tolist()
            for disj in disjs:
                if len(disj) < 2:
                    continue
                unfalsified: list[int] = []
                for d_id in disj:
                    nd = neg_map.get(d_id)
                    if nd is None or max_vals[nd] < cos_thr:
                        unfalsified.append(d_id)
                if len(unfalsified) == 0:
                    rem = disj[0]
                    if rem not in seen:
                        seen.add(rem)
                        cur_ax.append(rem)
                elif len(unfalsified) == 1:
                    rem = unfalsified[0]
                    if rem not in seen and max_vals[rem] < nov_thr:
                        if not forb_ids or float(S_mat[rem, forb_ids].max().item()) < f_thr:
                            seen.add(rem)
                            cur_ax.append(rem)

        if len(cur_ax) == prev_len:
            break
    return cur_ax


@torch.no_grad()
def _max_contradiction_cos(
    Z: torch.Tensor,
    proved_ids: list[int],
    neg_map: dict[int, int],
    *,
    sim_matrix: torch.Tensor | None = None,
) -> float:
    """
    Returns max cosine similarity between `NOT(a)` and any proved atom `b` across `a, b in proved_ids`.
    High score (`>= contra_cos_threshold`, calibrated strictly on val) indicates a derived contradiction.
    """
    if len(proved_ids) < 2:
        return 0.0
    neg_ids = [neg_map[aid] for aid in proved_ids if aid in neg_map]
    if not neg_ids:
        return 0.0
    if sim_matrix is not None:
        return float(sim_matrix[neg_ids][:, proved_ids].max().item())
    sims = torch.matmul(Z[neg_ids], Z[proved_ids].T)
    return float(sims.max().item())


@torch.no_grad()
def solve_disjunctive_cosine_fc(
    problem: HornProblem,
    Z: torch.Tensor,
    *,
    disjunctions: list[tuple[int, ...]] | None = None,
    neg_map: dict[int, int] | None = None,
    max_waves: int = 8,
    cos_threshold: float = 0.88,
    contra_cos_threshold: float = 0.96,
    enable_disj_split: bool = True,
    enable_reductio: bool = True,
    max_splits: int = 8,
) -> dict[str, Any]:
    """
    Non-Horn extension of Soft VSA Cosine Forward-Chaining on `S^{D-1}`:
      1. Runs base `solve_single_goal_cosine_fc` closure (`proved_base`).
      2. **Consistency Guard:** checks whether `proved_base` is already contradictory
         (`base_contra >= contra_cos_threshold`); if so, disables case-splitting and reductio
         to prevent *ex falso quodlibet* explosions on noisy parses!
      3. **Disjunctive Case-Splitting (`A || B`):** tests `T U {A}` and `T U {B}` (skipping
         splits where ALL branches contradict the base); succeeds if every non-contradictory
         branch proves the goal.
      4. **Reductio ad Absurdum:** tests whether `T U {NOT G}` (or both branches of a disjunction
         under `NOT G`) derives a contradiction with cosine `>= contra_cos_threshold`.
    """
    base_res = solve_single_goal_cosine_fc(
        problem,
        Z,
        max_waves=max_waves,
        cos_threshold=cos_threshold,
    )
    best_cos = float(base_res["max_cos"])
    method = "direct_fc"
    if best_cos >= 0.96 or not neg_map:
        base_res["method"] = method
        return base_res

    forb_list = list(problem.forbidden)
    disjs_all = list(disjunctions or [])
    proved_base = _cosine_closure_ids(
        Z,
        list(problem.axioms),
        problem.rules,
        forb_list,
        disjunctions=disjs_all,
        neg_map=neg_map,
        max_waves=max_waves,
        cos_threshold=cos_threshold,
    )
    # Check base consistency BEFORE returning on unit propagation to prevent ex falso bypass.
    base_contra = _max_contradiction_cos(Z, proved_base, neg_map)
    if base_contra >= float(contra_cos_threshold):
        out = dict(base_res)
        out["method"] = "base_inconsistent_guard"
        out["steps"] = []
        out["depth"] = 0
        return out
    if proved_base:
        up_cos = float(torch.matmul(Z[problem.goal : problem.goal + 1], Z[proved_base].T).max().item())
        if up_cos > best_cos:
            best_cos = up_cos
            method = "unit_propagation"
            if best_cos >= 0.96:
                out = dict(base_res)
                out["max_cos"] = best_cos
                out["energy_per_step"] = -9.95 * best_cos
                out["method"] = method
                out["steps"] = []
                out["depth"] = 0
                return out

    disjs = disjs_all[: int(max_splits)]

    # 3. Disjunctive case-splitting: for each `A_1 || ... || A_k`, check all branches
    if enable_disj_split and disjs:
        for disj in disjs:
            if len(disj) < 2 or len(disj) > 3:
                continue
            branch_eff: list[float] = []
            branch_contras: list[float] = []
            for d_id in disj:
                p_b = _cosine_closure_ids(
                    Z,
                    proved_base + [d_id],
                    problem.rules,
                    forb_list,
                    disjunctions=disjs_all,
                    neg_map=neg_map,
                    max_waves=max_waves,
                    cos_threshold=cos_threshold,
                )
                c_b = _max_contradiction_cos(Z, p_b, neg_map)
                g_b = float(torch.matmul(Z[problem.goal : problem.goal + 1], Z[p_b].T).max().item()) if p_b else 0.0
                branch_contras.append(c_b)
                branch_eff.append(c_b if c_b >= float(contra_cos_threshold) else g_b)
            # If ALL branches contradict the base, this disjunction is inconsistent with base -> skip!
            if all(c >= float(contra_cos_threshold) for c in branch_contras):
                continue
            split_cos = min(branch_eff)
            if split_cos > best_cos:
                best_cos = split_cos
                method = "disj_case_split"
                if best_cos >= 0.96:
                    break

    # 4. Reductio ad Absurdum: T U {NOT G} |- CONTRADICTION
    if enable_reductio and best_cos < 0.96 and problem.goal in neg_map:
        neg_g = neg_map[problem.goal]
        p_red = _cosine_closure_ids(
            Z,
            proved_base + [neg_g],
            problem.rules,
            forb_list,
            disjunctions=disjs_all,
            neg_map=neg_map,
            max_waves=max_waves,
            cos_threshold=cos_threshold,
        )
        c_red = _max_contradiction_cos(Z, p_red, neg_map)
        if c_red >= float(contra_cos_threshold) and c_red > best_cos:
            best_cos = c_red
            method = "reductio"
        elif enable_disj_split and disjs:
            for disj in disjs:
                if len(disj) < 2 or len(disj) > 3:
                    continue
                c_branches = []
                for d_id in disj:
                    p_rb = _cosine_closure_ids(
                        Z,
                        p_red + [d_id],
                        problem.rules,
                        forb_list,
                        disjunctions=disjs_all,
                        neg_map=neg_map,
                        max_waves=max_waves,
                        cos_threshold=cos_threshold,
                    )
                    c_branches.append(_max_contradiction_cos(Z, p_rb, neg_map))
                c_min = min(c_branches)
                if c_min >= float(contra_cos_threshold) and c_min > best_cos:
                    best_cos = c_min
                    method = "reductio_disj_split"
                    break

    out = dict(base_res)
    out["max_cos"] = best_cos
    out["energy_per_step"] = -9.95 * best_cos
    out["method"] = method
    if method != "direct_fc":
        out["steps"] = []
        out["depth"] = 0
    return out


def solve_single_goal_auto_depth(
    planner: HopfieldHornDAGPlanner,
    problem: HornProblem,
    Z: torch.Tensor,
    *,
    max_depth: int = 3,
    n_commit_waves: int = 2,
    lam_depth: float = 0.03,
    n_gd: int = 55,
    n_restarts: int = 24,
) -> dict[str, Any]:
    """
    Legacy/research Iterative Hopfield-IRED Commit-Cycle solver:
      - Wave 0 runs continuous Hopfield-IRED over `S in {0, 1, ..., max_depth}`.
      - If not yet proved (`energy > -9.65`), commits confident continuous depth-1 lemmas into
        `Axioms` (`_expand_continuous_lemmas_traced`) and runs another Hopfield-IRED pass (up to
        `n_commit_waves` waves), preserving full traced proof steps across commit waves.
    """
    cur_ax = list(problem.axioms)
    forb_list = list(problem.forbidden)
    parents: dict[int, tuple[int, int, int]] = {}
    best_e = 0.0
    best_obj = 1e9
    best_s = 0
    best_wave = 0
    best_steps: list[tuple[int, int, int]] = []

    for wave in range(int(n_commit_waves) + 1):
        if len(cur_ax) > 0:
            sims = torch.matmul(Z[problem.goal : problem.goal + 1], Z[cur_ax].T).squeeze(0)
            best_idx = int(torch.argmax(sims).item())
            max_cos = float(sims[best_idx].item())
            matched_id = int(cur_ax[best_idx])
        else:
            max_cos = 0.0
            matched_id = -1
        e0 = -9.95 * max_cos
        if e0 + float(lam_depth) * float(wave) < best_obj:
            best_obj = e0 + float(lam_depth) * float(wave)
            best_e = e0
            best_s = wave
            best_wave = wave
            best_steps = _reconstruct_proof_dag(matched_id, parents) if matched_id >= 0 else []
        if max_cos >= 0.96 or len(problem.rules) == 0:
            break

        wave_prob = HornProblem(axioms=cur_ax, rules=problem.rules, goal=problem.goal, forbidden=forb_list)
        A, P, Q, C, zg, zf = collate_horn_problems([wave_prob], Z, Z)
        for S in range(1, int(max_depth) + 1):
            X, Y, W = planner.plan(A, P, Q, C, zg, zf, n_steps_proof=S, n_gd=n_gd, n_restarts=n_restarts)
            with torch.no_grad():
                e_step = float(planner.total_energy(X, Y, W, A, P, Q, C, zf, beta=28.0).item()) / float(S)
            eff_depth = wave + S
            obj = e_step + float(lam_depth) * float(eff_depth)
            if obj < best_obj:
                best_obj = obj
                best_e = e_step
                best_s = eff_depth
                best_wave = wave
                xi = torch.argmax(torch.matmul(X[0], Z.T), dim=-1).cpu().tolist()
                yi = torch.argmax(torch.matmul(Y[0], Z.T), dim=-1).cpu().tolist()
                wi = torch.argmax(torch.matmul(W[0], Z.T), dim=-1).cpu().tolist()
                gd_steps = [(int(x), int(y), int(w)) for x, y, w in zip(xi, yi, wi)]
                prefix_steps: list[tuple[int, int, int]] = []
                seen_step: set[tuple[int, int, int]] = set()
                for x_id, y_id, _ in gd_steps:
                    for ps in _reconstruct_proof_dag(x_id, parents) + _reconstruct_proof_dag(y_id, parents):
                        if ps not in seen_step:
                            seen_step.add(ps)
                            prefix_steps.append(ps)
                best_steps = prefix_steps + [s_t for s_t in gd_steps if s_t not in seen_step]
            if e_step <= -9.65:
                break

        if best_e <= -9.65 or wave == int(n_commit_waves):
            break
        next_ax, new_parents = _expand_continuous_lemmas_traced(Z, cur_ax, problem.rules, forb_list)
        if len(next_ax) == len(cur_ax):
            break
        parents.update(new_parents)
        cur_ax = next_ax

    return {"energy_per_step": best_e, "depth": best_s, "commit_waves": best_wave, "steps": best_steps}
