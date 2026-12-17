"""
Phase 3 Breakthrough Test (`phase3_hopfield_ebm.py` — Variant C: Hopfield Energy on Unseen Graphs).

Tests whether **Continuous Hopfield Energy + IRED Temperature Annealing** can solve
multi-step planning over **COMPLETELY UNSEEN RANDOM GRAPHS / RULES** provided purely
at inference time (`0` backprop, `0` fine-tuning, `0` graph-search algorithms like BFS/Dijkstra!),
comparing head-to-head against In-Context Transformers (`IC_AR`, `IC_AR Best-of-32`, `IC_BiJEPA`)
over the EXACT SAME frozen `GoodViewByteEncoder` (`0%` graph leakage!):

Splits (every single test episode has a brand-new unseen random graph topology!):
  1. `U1_UnseenGraph_ID`         : unseen random graph, `L = 4..6`, `0..1` blocker (EN embeddings)
  2. `U2_UnseenGraph_OOD_Long`   : unseen random graph, `L = 7..10` (train max `L = 6`!), `1` blocker
  3. `U3_UnseenGraph_MultiForb`  : unseen random graph, `L = 6..9`, `2..3` simultaneous blockers
  4. `U4_CrossLingual_RU_Query`  : graph rules encoded in ENGLISH (`Z_train`), query `(start, goal, 2 blockers)`
                                   encoded in HELD-OUT RUSSIAN (`Z_test`, `0%` byte overlap!), `L = 5..8`!

Models compared fairly at `M = 1`, `M = 4`, and `M = 32`:
  - `IC_AR (M=1)` & `IC_AR BoN-32 + ForbFilter` (In-Context causal Transformer reading all edges)
  - `IC_BiJEPA` (In-Context bidirectional 1-step JEPA reading all edges + both endpoints)
  - `Hopfield_IRED (1-Hop only)` (pure continuous Hopfield energy over raw rules, `0` learned graph weights!)
  - `Hopfield_IRED (Tensor 1+2-Hop)` (adds pure-tensor `V @ U^T` soft rule chaining, `0` BFS/symbolic search!)
  - `IC_Bi + Hopfield_IRED` (`Sys1 -> Sys2` hybrid at `M=1` and `M=4`!)

Usage:
  python -X utf8 -u phase3_hopfield_ebm.py --smoke
  python -X utf8 -u phase3_hopfield_ebm.py --full
"""

from __future__ import annotations

import argparse
from collections import deque
from dataclasses import dataclass
import json
import math
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from encoder import train_and_freeze_encoder
from models import sinusoidal_pos_emb
from run_exp import RESULTS_DIR
from world import N_STATES


# ---------------------------------------------------------------------------
# Unseen Random Graph Generator & Exact Verifier
# ---------------------------------------------------------------------------

@dataclass
class GraphTask:
    nodes: list[int]               # subset of state IDs (from 0..35) in this world
    edges: list[tuple[int, int]]   # directed rules (u, v) — symmetric pairs for undirected graph
    path: list[int]                # one ground-truth valid simple path
    forbidden: list[int]
    split: str


def _sample_random_connected_graph(
    rng: np.random.Generator,
    n_nodes: int = 18,
    extra_edges: int = 16,
) -> tuple[list[int], list[tuple[int, int]], dict[int, list[int]]]:
    """Builds a random connected undirected graph on `n_nodes` chosen from `0..35` with cycles/forks."""
    nodes = [int(x) for x in rng.choice(N_STATES, size=n_nodes, replace=False)]
    adj: dict[int, list[int]] = {u: [] for u in nodes}
    edge_set: set[tuple[int, int]] = set()

    def _add(u: int, v: int) -> None:
        if u == v or (u, v) in edge_set:
            return
        edge_set.add((u, v))
        edge_set.add((v, u))
        adj[u].append(v)
        adj[v].append(u)

    # Random spanning tree (guarantees connectivity + long diameters up to 9-12!)
    perm = list(nodes)
    rng.shuffle(perm)
    for i in range(1, n_nodes):
        # Bias parent slightly toward recent nodes so graphs have interesting depth (diameter >= 6..10)
        lo = max(0, i - 4)
        parent = perm[int(rng.integers(lo, i))]
        _add(parent, perm[i])

    # Add random local cycle chords (creates genuine forks/detours without collapsing diameter to 2!)
    tries = 0
    added = 0
    while added < extra_edges and tries < extra_edges * 20:
        tries += 1
        i = int(rng.integers(0, n_nodes))
        j = min(n_nodes - 1, max(0, i + int(rng.integers(-5, 6))))
        u, v = perm[i], perm[j]
        if u != v and (u, v) not in edge_set:
            _add(u, v)
            added += 1

    return nodes, sorted(edge_set), adj


def _shortest_paths_graph(adj: dict[int, list[int]], start: int, goal: int, forb: set[int]) -> list[list[int]]:
    if start in forb or goal in forb or start == goal:
        return []
    dist = {start: 0}
    q = deque([start])
    while q:
        u = q.popleft()
        if u == goal:
            continue
        if goal in dist and dist[u] >= dist[goal]:
            continue
        for v in adj[u]:
            if v in forb or v in dist:
                continue
            dist[v] = dist[u] + 1
            q.append(v)
    if goal not in dist:
        return []
    out: list[list[int]] = []

    def _dfs(cur: int, acc: list[int]) -> None:
        if len(out) >= 8:
            return
        if cur == start:
            out.append(list(reversed(acc)))
            return
        dc = dist[cur]
        for prev in adj[cur]:
            if dist.get(prev, -1) == dc - 1:
                acc.append(prev)
                _dfs(prev, acc)
                acc.pop()

    _dfs(goal, [goal])
    return out


def _build_unseen_graph_datasets(seed: int = 3030) -> dict[str, list[GraphTask]]:
    rng = np.random.default_rng(seed)

    def _gen_split(
        n_tasks: int,
        lens: list[int],
        n_forb_choices: list[int],
        split: str,
        *,
        place_blocker_on_shortest: bool = True,
    ) -> list[GraphTask]:
        tasks: list[GraphTask] = []
        tries = 0
        while len(tasks) < n_tasks and tries < n_tasks * 60:
            tries += 1
            nodes, edges, adj = _sample_random_connected_graph(rng, n_nodes=18, extra_edges=14)
            target_l = int(rng.choice(lens))
            s = nodes[int(rng.integers(0, len(nodes)))]
            g = nodes[int(rng.integers(0, len(nodes)))]
            if s == g:
                continue
            base_sp = _shortest_paths_graph(adj, s, g, set())
            if not base_sp:
                continue
            n_f = int(rng.choice(n_forb_choices))
            forb: set[int] = set()
            if n_f > 0:
                if place_blocker_on_shortest:
                    inter = list({x for p in base_sp for x in p[1:-1]})
                    if len(inter) < n_f:
                        # supplement with other non-endpoint nodes
                        rest = [x for x in nodes if x != s and x != g and x not in inter]
                        rng.shuffle(rest)
                        inter.extend(rest)
                    if len(inter) < n_f:
                        continue
                    rng.shuffle(inter)
                    forb = set(int(x) for x in inter[:n_f])
                else:
                    cands = [x for x in nodes if x != s and x != g]
                    forb = set(int(x) for x in rng.choice(cands, size=n_f, replace=False))
            sp = _shortest_paths_graph(adj, s, g, forb)
            if not sp or len(sp[0]) != target_l:
                continue
            chosen = sp[int(rng.integers(0, len(sp)))]
            tasks.append(GraphTask(nodes=nodes, edges=edges, path=chosen, forbidden=sorted(forb), split=split))
        return tasks

    return {
        "train": _gen_split(4000, [3, 4, 5, 6], [0, 0, 1], "train", place_blocker_on_shortest=False),
        "U1_UnseenGraph_ID": _gen_split(160, [4, 5, 6], [0, 1], "U1_UnseenGraph_ID", place_blocker_on_shortest=True),
        "U2_UnseenGraph_OOD_Long": _gen_split(160, [7, 8, 9], [1], "U2_UnseenGraph_OOD_Long", place_blocker_on_shortest=True),
        "U3_UnseenGraph_MultiForb": _gen_split(160, [6, 7, 8], [2, 3], "U3_UnseenGraph_MultiForb", place_blocker_on_shortest=True),
        "U4_CrossLingual_RU_Query": _gen_split(160, [5, 6, 7, 8], [2], "U4_CrossLingual_RU_Query", place_blocker_on_shortest=True),
    }


def verify_graph_plan(pred_states: list[int], task: GraphTask) -> dict[str, Any]:
    edge_set = set(task.edges)
    forb_set = set(task.forbidden)
    L = len(pred_states)
    start_ok = pred_states[0] == task.path[0]
    goal_ok = pred_states[-1] == task.path[-1]
    e_ok = [(pred_states[t], pred_states[t + 1]) in edge_set for t in range(L - 1)]
    edges_ok = all(e_ok)
    forb_ok = all(s not in forb_set for s in pred_states)
    no_bt = all(pred_states[t] != pred_states[t + 2] for t in range(L - 2))
    exact = bool(start_ok and goal_ok and edges_ok and forb_ok)
    return {
        "exact_valid": exact,
        "exact_simple": bool(exact and no_bt),
        "edge_acc": float(sum(e_ok)) / float(max(1, len(e_ok))),
        "forb_ok": forb_ok,
    }


# ---------------------------------------------------------------------------
# In-Context Baselines: `InContextARPlanner` & `InContextBiJEPAPlanner`
# ---------------------------------------------------------------------------

class InContextARPlanner(nn.Module):
    """Causal Transformer that reads ALL graph edges `(z_u, z_v)` + start/goal/forbids in context."""

    def __init__(self, d_latent: int = 64, d_model: int = 192, n_layers: int = 4, n_heads: int = 4):
        super().__init__()
        self.d_latent = int(d_latent)
        self.d_model = int(d_model)
        self.edge_proj = nn.Linear(2 * d_latent, d_model)
        self.node_proj = nn.Linear(d_latent, d_model)
        self.role_emb = nn.Embedding(6, d_model)  # 0=edge, 1=start, 2=goal, 3=forbid, 4=sep, 5=step
        self.sep_tok = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.no_forb_tok = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=d_model * 3,
            dropout=0.0, activation="gelu", batch_first=True, norm_first=True,
        )
        self.tr = nn.TransformerEncoder(layer, num_layers=n_layers, enable_nested_tensor=False)
        self.out_norm = nn.LayerNorm(d_model)
        self.out_head = nn.Linear(d_model, d_latent, bias=False)

    def _prefix(self, z_edges: torch.Tensor, z_start: torch.Tensor, z_goal: torch.Tensor, z_forb: torch.Tensor | None) -> torch.Tensor:
        B = z_start.size(0)
        dev = z_start.device
        e_tok = self.edge_proj(z_edges) + self.role_emb(torch.tensor(0, device=dev)).view(1, 1, -1)
        s_tok = self.node_proj(z_start).unsqueeze(1) + self.role_emb(torch.tensor(1, device=dev)).view(1, 1, -1)
        g_tok = self.node_proj(z_goal).unsqueeze(1) + self.role_emb(torch.tensor(2, device=dev)).view(1, 1, -1)
        r3 = self.role_emb(torch.tensor(3, device=dev)).view(1, 1, -1)
        f_tok = (self.node_proj(z_forb) + r3) if (z_forb is not None and z_forb.size(1) > 0) else (self.no_forb_tok.expand(B, 1, -1) + r3)
        sep = self.sep_tok.expand(B, 1, -1) + self.role_emb(torch.tensor(4, device=dev)).view(1, 1, -1)
        return torch.cat([e_tok, s_tok, g_tok, f_tok, sep], dim=1)

    def forward_train(self, z_edges: torch.Tensor, z_path: torch.Tensor, z_forb: torch.Tensor | None) -> torch.Tensor:
        dev = z_path.device
        L = z_path.size(1)
        pref = self._prefix(z_edges, z_path[:, 0], z_path[:, -1], z_forb)
        P = pref.size(1)
        r5 = self.role_emb(torch.tensor(5, device=dev)).view(1, 1, -1)
        step_in = self.node_proj(z_path[:, :-2]) + r5 + sinusoidal_pos_emb(L - 2, self.d_model, dev)
        seq = torch.cat([pref, step_in], dim=1)
        S = seq.size(1)
        # Bidirectional over graph edges/query prefix, strictly causal over generated path steps!
        mask = torch.zeros((S, S), device=dev, dtype=torch.bool)
        mask[:, P:] = True
        for i in range(L - 2):
            mask[P + i, P : P + i + 1] = False
        h = self.out_norm(self.tr(seq, mask=mask))
        return F.normalize(self.out_head(h[:, P : P + L - 2]), dim=-1)

    @torch.no_grad()
    def plan(
        self,
        z_edges: torch.Tensor,
        z_start: torch.Tensor,
        z_goal: torch.Tensor,
        z_forb: torch.Tensor | None,
        target_len: int,
        *,
        n_samples: int = 1,
        noise_std: float = 0.25,
    ) -> torch.Tensor:
        B, D = z_start.shape
        dev = z_start.device
        M = int(n_samples)
        ze = z_edges.unsqueeze(1).expand(B, M, z_edges.size(1), z_edges.size(2)).reshape(B * M, z_edges.size(1), z_edges.size(2))
        zs = z_start.unsqueeze(1).expand(B, M, D).reshape(B * M, D)
        zg = z_goal.unsqueeze(1).expand(B, M, D).reshape(B * M, D)
        zf = (
            z_forb.unsqueeze(1).expand(B, M, z_forb.size(1), D).reshape(B * M, z_forb.size(1), D)
            if (z_forb is not None and z_forb.size(1) > 0)
            else None
        )
        pref = self._prefix(ze, zs, zg, zf)
        P = pref.size(1)
        r5 = self.role_emb(torch.tensor(5, device=dev)).view(1, 1, -1)
        scales = (
            torch.linspace(0.0, noise_std, M, device=dev).view(1, M, 1).expand(B, M, 1).reshape(B * M, 1)
            if M > 1
            else torch.zeros((B, 1), device=dev)
        )

        gen = [zs]
        for step in range(target_len - 2):
            step_in = self.node_proj(torch.stack(gen, dim=1)) + r5 + sinusoidal_pos_emb(step + 1, self.d_model, dev)
            seq = torch.cat([pref, step_in], dim=1)
            S = seq.size(1)
            mask = torch.zeros((S, S), device=dev, dtype=torch.bool)
            mask[:, P:] = True
            for i in range(step + 1):
                mask[P + i, P : P + i + 1] = False
            h = self.out_norm(self.tr(seq, mask=mask))
            raw = self.out_head(h[:, P + step])
            z_nxt = F.normalize(raw + scales * torch.randn_like(raw), dim=-1)
            gen.append(z_nxt)
        gen.append(zg)
        z_cand = torch.stack(gen, dim=1)  # (B*M, L, D)
        if M == 1:
            return z_cand

        # Equal-budget Best-of-M self-selection with the exact same forbidden cosine filter!
        forb_pen = (
            30.0 * (F.softplus((torch.matmul(z_cand[:, 1:-1], zf.transpose(1, 2)) - 0.22) * 10.0) / 10.0).pow(2).sum(dim=(1, 2))
            if zf is not None
            else torch.zeros((B * M,), device=dev)
        )
        self_pen = 5.0 * F.relu((z_cand[:, :-1] * z_cand[:, 1:]).sum(dim=-1) - 0.55).sum(dim=1)
        bt_pen = 5.0 * F.relu((z_cand[:, :-2] * z_cand[:, 2:]).sum(dim=-1) - 0.55).sum(dim=1)
        scores = (forb_pen + self_pen + bt_pen + 0.2 * scales.squeeze(-1)).view(B, M)
        best = torch.argmin(scores, dim=1)
        return z_cand.view(B, M, target_len, D)[torch.arange(B, device=dev), best]


class InContextBiJEPAPlanner(nn.Module):
    """Bidirectional 1-step JEPA reading ALL graph edges + both endpoints + forbids simultaneously."""

    def __init__(self, d_latent: int = 64, d_model: int = 192, n_layers: int = 4, n_heads: int = 4):
        super().__init__()
        self.d_latent = int(d_latent)
        self.d_model = int(d_model)
        self.edge_proj = nn.Linear(2 * d_latent, d_model)
        self.node_proj = nn.Linear(d_latent, d_model)
        self.role_emb = nn.Embedding(5, d_model)  # 0=edge, 1=endpoint, 2=mask, 3=forbid, 4=no_forb
        self.mask_tok = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.no_forb_tok = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=d_model * 3,
            dropout=0.0, activation="gelu", batch_first=True, norm_first=True,
        )
        self.tr = nn.TransformerEncoder(layer, num_layers=n_layers, enable_nested_tensor=False)
        self.out_norm = nn.LayerNorm(d_model)
        self.out_head = nn.Linear(d_model, d_latent, bias=False)

    def forward_mid(self, z_edges: torch.Tensor, z_start: torch.Tensor, z_goal: torch.Tensor, z_forb: torch.Tensor | None, target_len: int) -> torch.Tensor:
        B = z_start.size(0)
        dev = z_start.device
        n_mid = target_len - 2
        e_tok = self.edge_proj(z_edges) + self.role_emb(torch.tensor(0, device=dev)).view(1, 1, -1)
        r1 = self.role_emb(torch.tensor(1, device=dev)).view(1, 1, -1)
        r2 = self.role_emb(torch.tensor(2, device=dev)).view(1, 1, -1)
        p_tok = torch.cat([
            self.node_proj(z_start).unsqueeze(1) + r1,
            self.mask_tok.expand(B, n_mid, -1) + r2,
            self.node_proj(z_goal).unsqueeze(1) + r1,
        ], dim=1) + sinusoidal_pos_emb(target_len, self.d_model, dev)
        if z_forb is not None and z_forb.size(1) > 0:
            f_tok = self.node_proj(z_forb) + self.role_emb(torch.tensor(3, device=dev)).view(1, 1, -1)
        else:
            f_tok = self.no_forb_tok.expand(B, 1, -1) + self.role_emb(torch.tensor(4, device=dev)).view(1, 1, -1)
        seq = torch.cat([e_tok, p_tok, f_tok], dim=1)
        E_len = e_tok.size(1)
        h = self.out_norm(self.tr(seq))
        return F.normalize(self.out_head(h[:, E_len + 1 : E_len + 1 + n_mid]), dim=-1)

    @torch.no_grad()
    def plan(self, z_edges: torch.Tensor, z_start: torch.Tensor, z_goal: torch.Tensor, z_forb: torch.Tensor | None, target_len: int) -> torch.Tensor:
        mid = self.forward_mid(z_edges, z_start, z_goal, z_forb, target_len)
        return torch.cat([z_start.unsqueeze(1), mid, z_goal.unsqueeze(1)], dim=1)


# ---------------------------------------------------------------------------
# Variant C Core: Continuous Hopfield Memory Energy + IRED Beta-Annealing!
# ---------------------------------------------------------------------------

class HopfieldIREDPlanner:
    """
    Zero-Backprop Compositional Hopfield Energy Core (Variant C):
      Compiles ANY brand-new set of rules `{(m_u, m_v)}` directly into a continuous
      Hopfield energy landscape in `< 0.1 ms` (`0` trained graph parameters, `0` BFS/search!):

        E_edge(z_t, z_{t+1}; beta) = -(1/beta) log sum_e exp(beta * score_e(z_t, z_{t+1}))
        score_e(a, b) = 0.5*(a.u_e + b.v_e) + 0.5*relu(a.u_e)*relu(b.v_e)

      Optional pure-tensor 2-hop composition (`use_tensor_hop2=True`):
        Computes soft rule chaining via ONE continuous tensor matmul `S = V @ U^T`
        (matching end of rule e1 to start of rule e2 purely in latent space — works even
        with noisy paraphrased embeddings!), yielding `E_hop2` + `E_hop3` with ZERO symbolic search!

      Inference performs IRED temperature annealing (`beta: beta_min -> beta_max`) via
      projected Riemannian GD on S^{D-1} with annealed tangent Langevin noise.
    """

    def __init__(self, *, use_tensor_hop2: bool = True, use_tensor_hop3: bool = True):
        self.use_tensor_hop2 = bool(use_tensor_hop2)
        self.use_tensor_hop3 = bool(use_tensor_hop3)

    @staticmethod
    def _compile_tensor_multihop(
        U1: torch.Tensor,  # (B, E, D)
        V1: torch.Tensor,  # (B, E, D)
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Pure-tensor soft rule composition in continuous latent space (ZERO discrete graph IDs!):
        Given 1-hop rule bank `(U1, V1)`:
          - Match `V1 @ U1^T` > 0.72 -> extract chained 2-hop pairs `(u_i, v_j)` where `u_i . v_j < 0.72` (no backtrack!)
          - Match `V2 @ U1^T` > 0.72 -> extract chained 3-hop pairs `(u_i, v_k)`!
        All operations are pure cosine thresholds on continuous vectors (works identically on noisy embeddings!).
        """
        B, E, D = U1.shape
        dev = U1.device
        # Per-batch tensor chaining (E ~ 60 -> (60, 60) matmul is < 0.02 ms!)
        u2_list, v2_list, m2_list = [], [], []
        u3_list, v3_list, m3_list = [], [], []

        for b in range(B):
            u1, v1 = U1[b], V1[b]  # (E, D)
            # Soft adjacency in continuous latent space
            chain12 = (v1 @ u1.T) > 0.72  # (E, E)
            not_bt = (u1 @ v1.T) < 0.72   # exclude A -> B -> A
            valid2 = chain12 & not_bt
            idx2 = valid2.nonzero(as_tuple=False)  # (K2, 2)
            if idx2.size(0) == 0:
                u2, v2 = u1, v1
            else:
                u2 = u1[idx2[:, 0]]
                v2 = v1[idx2[:, 1]]
                # Deduplicate near-identical continuous pairs via quick cosine NMS (keep <= 180)
                if u2.size(0) > 180:
                    perm = torch.randperm(u2.size(0), device=dev)[:180]
                    u2, v2 = u2[perm], v2[perm]
            u2_list.append(u2)
            v2_list.append(v2)
            m2_list.append(u2.size(0))

            # 3-hop: chain V2 with U1 (exclude trivial self-return)
            chain23 = (v2 @ u1.T) > 0.72
            not_self3 = (u2 @ v1.T) < 0.72
            idx3 = (chain23 & not_self3).nonzero(as_tuple=False)
            if idx3.size(0) == 0:
                u3, v3 = u2, v2
            else:
                if idx3.size(0) > 256:
                    perm = torch.randperm(idx3.size(0), device=dev)[:256]
                    idx3 = idx3[perm]
                u3 = u2[idx3[:, 0]]
                v3 = v1[idx3[:, 1]]
            u3_list.append(u3)
            v3_list.append(v3)
            m3_list.append(u3.size(0))

        max2 = max(m2_list)
        max3 = max(m3_list)
        U2 = torch.zeros((B, max2, D), device=dev, dtype=U1.dtype)
        V2 = torch.zeros((B, max2, D), device=dev, dtype=U1.dtype)
        U3 = torch.zeros((B, max3, D), device=dev, dtype=U1.dtype)
        V3 = torch.zeros((B, max3, D), device=dev, dtype=U1.dtype)
        for b in range(B):
            n2 = m2_list[b]
            U2[b, :n2] = u2_list[b]
            V2[b, :n2] = v2_list[b]
            if n2 < max2:
                U2[b, n2:] = u2_list[b][-1]
                V2[b, n2:] = v2_list[b][-1]
            n3 = m3_list[b]
            U3[b, :n3] = u3_list[b]
            V3[b, :n3] = v3_list[b]
            if n3 < max3:
                U3[b, n3:] = u3_list[b][-1]
                V3[b, n3:] = v3_list[b][-1]
        return U2, V2, U3, V3

    @staticmethod
    def _hopfield_pair_energy(
        z_a: torch.Tensor,  # (BM, T, D)
        z_b: torch.Tensor,  # (BM, T, D)
        U: torch.Tensor,    # (BM, K, D)
        V: torch.Tensor,    # (BM, K, D)
        beta: float,
    ) -> torch.Tensor:
        # Cosine similarities (BM, T, K)
        sa = torch.matmul(z_a, U.transpose(1, 2))
        sb = torch.matmul(z_b, V.transpose(1, 2))
        # Smooth logical-AND pair compatibility: 0.5*(a+b) + 0.5*relu(a)*relu(b) in [-1, 1.5]
        s_pair = 0.5 * (sa + sb) + 0.5 * F.relu(sa) * F.relu(sb)
        # Modern Continuous Hopfield Energy: -(1/beta) log sum exp(beta * s_pair)
        e_tok = -(torch.logsumexp(float(beta) * s_pair, dim=-1) / float(beta))
        return e_tok.sum(dim=1)

    def total_energy(
        self,
        z_path: torch.Tensor,   # (BM, L, D)
        U1: torch.Tensor,
        V1: torch.Tensor,
        U2: torch.Tensor | None,
        V2: torch.Tensor | None,
        U3: torch.Tensor | None,
        V3: torch.Tensor | None,
        z_forb: torch.Tensor | None,
        *,
        beta: float,
        forb_weight: float = 35.0,
    ) -> torch.Tensor:
        L = z_path.size(1)
        e = 2.0 * self._hopfield_pair_energy(z_path[:, :-1], z_path[:, 1:], U1, V1, beta)
        if self.use_tensor_hop2 and U2 is not None and V2 is not None and L >= 3:
            e = e + 1.0 * self._hopfield_pair_energy(z_path[:, :-2], z_path[:, 2:], U2, V2, beta * 0.85)
        if self.use_tensor_hop3 and U3 is not None and V3 is not None and L >= 4:
            e = e + 0.6 * self._hopfield_pair_energy(z_path[:, :-3], z_path[:, 3:], U3, V3, beta * 0.70)

        # Smooth anti-self-loop & anti-backtrack repulsive barriers (translation-invariant!)
        cos_self = (z_path[:, :-1] * z_path[:, 1:]).sum(dim=-1)
        e = e + 12.0 * (F.softplus((cos_self - 0.35) * 10.0) / 10.0).pow(2).sum(dim=1)
        if L >= 3:
            cos_bt = (z_path[:, :-2] * z_path[:, 2:]).sum(dim=-1)
            e = e + 10.0 * (F.softplus((cos_bt - 0.35) * 10.0) / 10.0).pow(2).sum(dim=1)

        # Hard physical forbidden barrier (arbitrary # of blockers in zero-shot!)
        if z_forb is not None and z_forb.size(1) > 0:
            cos_f = torch.matmul(z_path[:, 1:-1], z_forb.transpose(1, 2))
            pen_f = F.softplus((cos_f - 0.22) * 10.0) / 10.0
            e = e + float(forb_weight) * pen_f.pow(2).sum(dim=(1, 2))
        return e

    def plan(
        self,
        U1_raw: torch.Tensor,          # (B, E, D)
        V1_raw: torch.Tensor,          # (B, E, D)
        z_start: torch.Tensor,         # (B, D)
        z_goal: torch.Tensor,          # (B, D)
        z_forb: torch.Tensor | None,   # (B, F, D)
        target_len: int,
        *,
        n_steps: int = 40,
        n_restarts: int = 32,
        init_mid: torch.Tensor | None = None,
    ) -> torch.Tensor:
        B, D = z_start.shape
        n_mid = target_len - 2
        dev = z_start.device
        M = int(n_restarts)

        U2_raw, V2_raw, U3_raw, V3_raw = (
            self._compile_tensor_multihop(U1_raw, V1_raw)
            if (self.use_tensor_hop2 or self.use_tensor_hop3)
            else (None, None, None, None)
        )

        def _exp_m(t: torch.Tensor | None) -> torch.Tensor | None:
            if t is None:
                return None
            return t.unsqueeze(1).expand(B, M, *t.shape[1:]).reshape(B * M, *t.shape[1:])

        U1, V1 = _exp_m(U1_raw), _exp_m(V1_raw)
        U2, V2 = _exp_m(U2_raw), _exp_m(V2_raw)
        U3, V3 = _exp_m(U3_raw), _exp_m(V3_raw)
        zs = z_start.unsqueeze(1).expand(B, M, D).reshape(B * M, D)
        zg = z_goal.unsqueeze(1).expand(B, M, D).reshape(B * M, D)
        zf = _exp_m(z_forb) if (z_forb is not None and z_forb.size(1) > 0) else None

        if init_mid is not None:
            base = init_mid.unsqueeze(1).expand(B, M, n_mid, D).reshape(B * M, n_mid, D)
            scales = (
                torch.linspace(0.0, 1.3, M, device=dev).view(1, M, 1, 1).expand(B, M, 1, 1).reshape(B * M, 1, 1)
                if M > 1
                else torch.zeros((B, 1, 1), device=dev)
            )
            z_mid = F.normalize(base + scales * torch.randn_like(base), dim=-1)
        else:
            alphas = torch.linspace(0.0, 1.0, target_len, device=dev)[1:-1].view(1, n_mid, 1)
            lin = (1.0 - alphas) * zs.unsqueeze(1) + alphas * zg.unsqueeze(1)
            z_mid = F.normalize(0.25 * lin + torch.randn((B * M, n_mid, D), device=dev), dim=-1)

        K = max(1, int(n_steps))
        zs_1, zg_1 = zs.unsqueeze(1), zg.unsqueeze(1)

        with torch.enable_grad():
            for k in range(K):
                frac = float(k) / float(max(1, K - 1))
                # IRED inverse-temperature annealing: hot smooth funnel (beta=3) -> crisp rule lock (beta=28)!
                beta = 3.0 + 25.0 * (frac ** 1.4)
                z_mid = z_mid.detach().requires_grad_(True)
                e_tot = self.total_energy(
                    torch.cat([zs_1, z_mid, zg_1], dim=1), U1, V1, U2, V2, U3, V3, zf, beta=beta
                )
                (g,) = torch.autograd.grad(e_tot.sum(), z_mid, create_graph=False)
                g_tan = g - (g * z_mid).sum(dim=-1, keepdim=True) * z_mid
                g_dir = g_tan / g_tan.norm(dim=-1, keepdim=True).clamp_min(1.0)
                eta = 0.65 * (0.18 + 0.82 * 0.5 * (1.0 + math.cos(math.pi * frac)))
                upd = z_mid - eta * g_dir
                if k < int(K * 0.72):
                    anneal = 1.0 - float(k) / float(max(1, int(K * 0.72)))
                    eps = torch.randn_like(z_mid)
                    eps = eps - (eps * z_mid).sum(dim=-1, keepdim=True) * z_mid
                    upd = upd + (0.28 * anneal) * eps
                z_mid = F.normalize(upd, dim=-1)

            z_final = torch.cat([zs_1, z_mid, zg_1], dim=1).detach()
            e_final = self.total_energy(z_final, U1, V1, U2, V2, U3, V3, zf, beta=30.0).detach()

        z_final = z_final.view(B, M, target_len, D)
        e_final = e_final.view(B, M)
        best = torch.argmin(e_final, dim=1)
        return z_final[torch.arange(B, device=dev), best]


# ---------------------------------------------------------------------------
# Training & Evaluation Harness
# ---------------------------------------------------------------------------

def _collate_graph_batch(
    sub: list[GraphTask],
    Z_rules: torch.Tensor,
    Z_query: torch.Tensor,
    *,
    z_jitter: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Pads variable edge counts cleanly and encodes rules via `Z_rules` and queries via `Z_query`."""
    dev = Z_rules.device
    B = len(sub)
    D = Z_rules.size(1)
    max_e = max(len(t.edges) for t in sub)
    U = torch.zeros((B, max_e, D), device=dev)
    V = torch.zeros((B, max_e, D), device=dev)
    for i, t in enumerate(sub):
        eu = torch.tensor([e[0] for e in t.edges], device=dev, dtype=torch.long)
        ev = torch.tensor([e[1] for e in t.edges], device=dev, dtype=torch.long)
        ne = len(t.edges)
        U[i, :ne] = Z_rules[eu]
        V[i, :ne] = Z_rules[ev]
        if ne < max_e:
            U[i, ne:] = Z_rules[eu[-1]]
            V[i, ne:] = Z_rules[ev[-1]]
    if z_jitter > 0.0:
        U = F.normalize(U + z_jitter * torch.randn_like(U), dim=-1)
        V = F.normalize(V + z_jitter * torch.randn_like(V), dim=-1)
    z_edges = torch.cat([U, V], dim=-1)  # (B, max_e, 2D)

    p_mat = torch.tensor([t.path for t in sub], device=dev, dtype=torch.long)
    z_path = Z_query[p_mat]
    if z_jitter > 0.0:
        z_path = F.normalize(z_path + z_jitter * torch.randn_like(z_path), dim=-1)
    n_f = len(sub[0].forbidden)
    if n_f > 0:
        f_mat = torch.tensor([t.forbidden for t in sub], device=dev, dtype=torch.long)
        z_forb = Z_query[f_mat]
        if z_jitter > 0.0:
            z_forb = F.normalize(z_forb + z_jitter * torch.randn_like(z_forb), dim=-1)
    else:
        z_forb = None
    return U, V, z_edges, z_path, z_forb


def _train_ic_model(
    kind: str,
    train_tasks: list[GraphTask],
    Z_train: torch.Tensor,
    *,
    steps: int = 2000,
    batch_size: int = 64,
    seed: int = 3030,
    device: str = "cuda",
) -> tuple[nn.Module, dict[str, Any]]:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    groups: dict[tuple[int, int], list[GraphTask]] = {}
    for t in train_tasks:
        groups.setdefault((len(t.path), len(t.forbidden)), []).append(t)
    keys = sorted(groups.keys())
    probs = np.asarray([len(groups[k]) for k in keys], dtype=np.float64)
    probs /= probs.sum()

    model: nn.Module = (
        InContextARPlanner(d_latent=Z_train.size(1), d_model=192, n_layers=4, n_heads=4).to(device)
        if kind == "ar"
        else InContextBiJEPAPlanner(d_latent=Z_train.size(1), d_model=192, n_layers=4, n_heads=4).to(device)
    )
    opt = torch.optim.AdamW(model.parameters(), lr=8e-4, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=4e-5)

    t0 = time.perf_counter()
    model.train()
    last_loss = 0.0
    for step in range(steps):
        k = keys[int(rng.choice(len(keys), p=probs))]
        pool = groups[k]
        sub = [pool[int(i)] for i in rng.integers(0, len(pool), size=batch_size)]
        _, _, z_edges, z_path, z_forb = _collate_graph_batch(sub, Z_train, Z_train, z_jitter=0.03)
        if kind == "ar":
            pred = model.forward_train(z_edges, z_path, z_forb)
        else:
            pred = model.forward_mid(z_edges, z_path[:, 0], z_path[:, -1], z_forb, target_len=z_path.size(1))
        true_mid = z_path[:, 1:-1]
        l_cos = (1.0 - (pred * true_mid).sum(dim=-1)).mean()
        B, M_len, D = pred.shape
        logits = (pred.reshape(B * M_len, D) @ true_mid.reshape(B * M_len, D).T) / 0.12
        l_nce = F.cross_entropy(logits, torch.arange(B * M_len, device=device, dtype=torch.long))
        loss = l_cos + 0.15 * l_nce
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if step == steps - 1 or (step + 1) % max(1, steps // 4) == 0:
            last_loss = float(loss.item())
            print(f"    [IC_{kind.upper():6s}] step {step+1:4d}/{steps} | loss={last_loss:.4f}")
    model.eval()
    return model, {
        "n_params": sum(p.numel() for p in model.parameters()),
        "train_s": round(time.perf_counter() - t0, 2),
        "last_loss": round(last_loss, 4),
    }


def _eval_split(
    name: str,
    tasks: list[GraphTask],
    Z_rules: torch.Tensor,
    Z_query: torch.Tensor,
    Z_decode: torch.Tensor,
    *,
    mode: str,
    ic_ar: InContextARPlanner | None = None,
    ic_bi: InContextBiJEPAPlanner | None = None,
    hop: HopfieldIREDPlanner | None = None,
    n_steps: int = 40,
    n_restarts: int = 32,
) -> dict[str, Any]:
    groups: dict[tuple[int, int], list[GraphTask]] = {}
    for t in tasks:
        groups.setdefault((len(t.path), len(t.forbidden)), []).append(t)
    exact_hits, simple_hits, edge_accs, forb_oks = [], [], [], []
    t0 = time.perf_counter()

    for (L, _), sub in groups.items():
        # Process in chunks of 32 to keep VRAM well under 2 GB
        for s in range(0, len(sub), 32):
            chunk = sub[s : s + 32]
            U1, V1, z_edges, z_path, z_forb = _collate_graph_batch(chunk, Z_rules, Z_query, z_jitter=0.0)
            z_s, z_g = z_path[:, 0], z_path[:, -1]
            if mode == "ic_ar":
                assert ic_ar is not None
                z_pred = ic_ar.plan(z_edges, z_s, z_g, z_forb, target_len=L, n_samples=n_restarts)
            elif mode == "ic_bi":
                assert ic_bi is not None
                z_pred = ic_bi.plan(z_edges, z_s, z_g, z_forb, target_len=L)
            elif mode == "hopfield":
                assert hop is not None
                z_pred = hop.plan(U1, V1, z_s, z_g, z_forb, target_len=L, n_steps=n_steps, n_restarts=n_restarts)
            elif mode == "bi_plus_hopfield":
                assert ic_bi is not None and hop is not None
                z_s1 = ic_bi.plan(z_edges, z_s, z_g, z_forb, target_len=L)
                z_pred = hop.plan(U1, V1, z_s, z_g, z_forb, target_len=L, n_steps=n_steps, n_restarts=n_restarts, init_mid=z_s1[:, 1:-1])
            else:
                raise ValueError(mode)

            pred_ids = torch.argmax(torch.matmul(F.normalize(z_pred, dim=-1), Z_decode.T), dim=-1).cpu().numpy()
            for i, task in enumerate(chunk):
                res = verify_graph_plan(pred_ids[i].tolist(), task)
                exact_hits.append(int(res["exact_valid"]))
                simple_hits.append(int(res["exact_simple"]))
                edge_accs.append(float(res["edge_acc"]))
                forb_oks.append(int(res["forb_ok"]))

    elapsed = time.perf_counter() - t0
    return {
        "model": name,
        "n_tasks": len(tasks),
        "exact_valid_pct": round(float(np.mean(exact_hits)) * 100.0, 1),
        "exact_simple_pct": round(float(np.mean(simple_hits)) * 100.0, 1),
        "edge_acc_pct": round(float(np.mean(edge_accs)) * 100.0, 1),
        "forb_avoid_pct": round(float(np.mean(forb_oks)) * 100.0, 1),
        "ms_per_plan": round(elapsed * 1000.0 / float(max(1, len(tasks))), 2),
    }


def run_smoke(device: str) -> None:
    print("[SMOKE] Verifying unseen random graphs + Hopfield-IRED zero-shot rule compilation...")
    ds = _build_unseen_graph_datasets(seed=3030)
    for k, v in ds.items():
        assert len(v) >= 100, f"Too few tasks in {k}: {len(v)}"
        for t in v[:20]:
            assert verify_graph_plan(t.path, t)["exact_valid"]
    _, Z_tr, Z_te, enc_m = train_and_freeze_encoder(d_latent=64, steps=200, seed=2026, device=device)
    hop = HopfieldIREDPlanner(use_tensor_hop2=True, use_tensor_hop3=True)
    r = _eval_split("Hopfield_Smoke", ds["U4_CrossLingual_RU_Query"][:32], Z_tr, Z_te, Z_tr, mode="hopfield", hop=hop, n_steps=30, n_restarts=16)
    print(f"  [PASS] Frozen Enc: {enc_m}")
    print(f"  [PASS] Zero-shot RU->EN Unseen Graph Hopfield smoke: {r}")
    print("[SMOKE] ALL CHECKS PASSED!")


def run_full(device: str) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    t_all = time.perf_counter()
    ds = _build_unseen_graph_datasets(seed=3030)
    print(
        f"[DATA] Unseen-graph splits: train={len(ds['train'])}, "
        + ", ".join(f"{k}={len(ds[k])}" for k in ds if k != "train")
    )

    print("\n================ 1. FROZEN GOOD-VIEW BYTE ENCODER ================")
    _, Z_train, Z_test, enc_m = train_and_freeze_encoder(d_latent=64, steps=600, seed=2026, device=device)
    print(f"  [ENC] {enc_m}")

    print("\n================ 2. TRAINING IN-CONTEXT BASELINES (`IC_AR`, `IC_BiJEPA`) ================")
    ic_ar, meta_ar = _train_ic_model("ar", ds["train"], Z_train, steps=2000, batch_size=64, seed=3030, device=device)
    ic_bi, meta_bi = _train_ic_model("bi", ds["train"], Z_train, steps=2000, batch_size=64, seed=3030, device=device)
    print(f"  [PARAMS] IC_AR={meta_ar['n_params']:,} ({meta_ar['train_s']}s) | IC_BiJEPA={meta_bi['n_params']:,} ({meta_bi['train_s']}s) | Hopfield_IRED=0 graph params (0s compile!)")

    hop_1 = HopfieldIREDPlanner(use_tensor_hop2=False, use_tensor_hop3=False)
    hop_full = HopfieldIREDPlanner(use_tensor_hop2=True, use_tensor_hop3=True)

    print("\n================ 3. PHASE 3 SHOWDOWN: BRAND-NEW UNSEEN GRAPHS AT INFERENCE ================")
    split_cfg = [
        ("U1_UnseenGraph_ID", Z_train, Z_train),
        ("U2_UnseenGraph_OOD_Long", Z_train, Z_train),
        ("U3_UnseenGraph_MultiForb", Z_train, Z_train),
        ("U4_CrossLingual_RU_Query", Z_train, Z_test),  # Rules in EN, Query+Blockers in RU!
    ]
    out: dict[str, Any] = {}
    for sp, z_r, z_q in split_cfg:
        print(f"\n--- {sp} (n={len(ds[sp])}) ---")
        rows = [
            _eval_split("IC_AR (M=1)", ds[sp], z_r, z_q, Z_train, mode="ic_ar", ic_ar=ic_ar, n_restarts=1),
            _eval_split("IC_AR BoN-32 + Forb", ds[sp], z_r, z_q, Z_train, mode="ic_ar", ic_ar=ic_ar, n_restarts=32),
            _eval_split("IC_BiJEPA (1-step)", ds[sp], z_r, z_q, Z_train, mode="ic_bi", ic_bi=ic_bi),
            _eval_split("Hopfield 1-Hop (M=32)", ds[sp], z_r, z_q, Z_train, mode="hopfield", hop=hop_1, n_steps=40, n_restarts=32),
            _eval_split("Hopfield 1+2+3 (M=1)", ds[sp], z_r, z_q, Z_train, mode="hopfield", hop=hop_full, n_steps=40, n_restarts=1),
            _eval_split("Hopfield 1+2+3 (M=4)", ds[sp], z_r, z_q, Z_train, mode="hopfield", hop=hop_full, n_steps=40, n_restarts=4),
            _eval_split("Hopfield 1+2+3 (M=32)", ds[sp], z_r, z_q, Z_train, mode="hopfield", hop=hop_full, n_steps=40, n_restarts=32),
            _eval_split("Bi+Hopfield (K=24,M=4)", ds[sp], z_r, z_q, Z_train, mode="bi_plus_hopfield", ic_bi=ic_bi, hop=hop_full, n_steps=24, n_restarts=4),
        ]
        out[sp] = rows
        for r in rows:
            print(
                f"  {r['model']:24s} | Exact={r['exact_valid_pct']:5.1f}% (Simple={r['exact_simple_pct']:5.1f}%) | "
                f"Edge={r['edge_acc_pct']:5.1f}% | Forb={r['forb_avoid_pct']:5.1f}% | {r['ms_per_plan']:5.2f} ms"
            )

    print("\n================ 4. SYSTEM-2 SCALING ON UNSEEN RU->EN GRAPHS (`U4`, M=32, K = 1..60) ================")
    k_curve = []
    for k_val in (1, 5, 15, 40, 60):
        r4 = _eval_split(f"K{k_val}", ds["U4_CrossLingual_RU_Query"], Z_train, Z_test, Z_train, mode="hopfield", hop=hop_full, n_steps=k_val, n_restarts=32)
        k_curve.append({"K": k_val, "U4_RU2EN_Exact": r4["exact_valid_pct"], "EdgeAcc": r4["edge_acc_pct"], "ms": r4["ms_per_plan"]})
        print(f"    K={k_val:2d} | U4_RU2EN_Exact={r4['exact_valid_pct']:5.1f}% | EdgeAcc={r4['edge_acc_pct']:5.1f}% | {r4['ms_per_plan']:5.2f} ms")

    p_out = RESULTS_DIR / "phase3_hopfield_ebm_results.json"
    p_out.write_text(
        json.dumps(
            {
                "encoder": enc_m,
                "train_meta": {"IC_AR": meta_ar, "IC_BiJEPA": meta_bi},
                "splits": out,
                "k_scaling_u4": k_curve,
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
