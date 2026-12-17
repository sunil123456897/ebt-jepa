"""
Textual State-Transition World with Paraphrased Good Views (`world.py`).

A 6x6 grid world (36 distinct semantic rooms/locations, 4-connected N/S/E/W):
  - Every state `s = (r, c)` has 4 distinct textual descriptions (2 train views +
    2 held-out test views with disjoint phrasing/templates) so `GoodViewEncoder`
    learns a smooth Platonic state manifold from raw UTF-8 bytes WITHOUT ever seeing
    the transition graph!
  - Generates 4 strict evaluation splits:
      1. `T1_ID_Basic`        : lengths 4..6, 0..1 forbidden state (in-distribution)
      2. `T2_Fork_Bimodal`    : length 5, two symmetric shortest paths around a central blocker
      3. `T3_OOD_Long`        : lengths 7..10, 1 forbidden state (strictly longer than train!)
      4. `T4_OOD_MultiForbid` : lengths 6..9, 2..3 simultaneous forbidden states (zero-shot!)
  - Provides a 100% exact plan verifier (start, goal, every edge Manhattan==1, 0 forbidden hits).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Any

import numpy as np

GRID_H = 6
GRID_W = 6
N_STATES = GRID_H * GRID_W

# 6 distinct row zones x 6 distinct column landmarks -> 36 unique semantic states
ROW_ZONES_TRAIN_A = ["northern", "eastern", "central", "western", "southern", "coastal"]
ROW_ZONES_TRAIN_B = ["arctic", "sunrise", "midland", "sunset", "tropic", "seaside"]
ROW_ZONES_TEST_A = ["polar", "orient", "heartland", "occident", "equator", "harbor"]
ROW_ZONES_TEST_B = ["северная", "восточная", "центральная", "западная", "южная", "береговая"]

COL_PLACES_TRAIN_A = ["foundry", "library", "observatory", "greenhouse", "dockyard", "citadel"]
COL_PLACES_TRAIN_B = ["forge", "archive", "planetarium", "conservatory", "shipyard", "fortress"]
COL_PLACES_TEST_A = ["smeltery", "scriptorium", "telescope hall", "botanical dome", "pier basin", "bastion"]
COL_PLACES_TEST_B = ["кузница", "библиотека", "обсерватория", "оранжерея", "верфь", "цитадель"]


def state_to_rc(s: int) -> tuple[int, int]:
    return divmod(int(s), GRID_W)


def rc_to_state(r: int, c: int) -> int:
    return int(r) * GRID_W + int(c)


def neighbors(s: int) -> list[int]:
    r, c = state_to_rc(s)
    out: list[int] = []
    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        nr, nc = r + dr, c + dc
        if 0 <= nr < GRID_H and 0 <= nc < GRID_W:
            out.append(rc_to_state(nr, nc))
    return out


def is_valid_edge(u: int, v: int) -> bool:
    r1, c1 = state_to_rc(u)
    r2, c2 = state_to_rc(v)
    return abs(r1 - r2) + abs(c1 - c2) == 1


def state_views(s: int) -> dict[str, list[str]]:
    """
    Returns train views and strictly held-out compositional test views for state `s`:
      - `train` sees cross-language & synonym pairs where row/col stems appear separately.
      - `test` combines unseen phrasing templates + pure Russian `(ROW_RU + COL_RU)` pairs
        that NEVER appeared together during encoder training!
    """
    r, c = state_to_rc(s)
    return {
        "train": [
            f"sector {ROW_ZONES_TRAIN_A[r]} {COL_PLACES_TRAIN_A[c]}",
            f"inside the {ROW_ZONES_TRAIN_B[r]} {COL_PLACES_TRAIN_B[c]} wing",
        ],
        "test": [
            f"passageway of {ROW_ZONES_TRAIN_B[r]} {COL_PLACES_TRAIN_A[c]} district",
            f"зона {ROW_ZONES_TEST_B[r]} {COL_PLACES_TEST_B[c]}",
        ],
        "train_extra": [
            f"chamber of {ROW_ZONES_TRAIN_A[r]} {COL_PLACES_TRAIN_B[c]}",
            f"пункт {ROW_ZONES_TEST_B[r]} {COL_PLACES_TRAIN_A[c]}",
            f"зал {ROW_ZONES_TRAIN_A[r]} {COL_PLACES_TEST_B[c]}",
            f"corridor {ROW_ZONES_TRAIN_B[r]} {COL_PLACES_TEST_B[c]}",
        ],
    }


def find_shortest_paths(
    start: int,
    goal: int,
    forbidden: set[int],
    *,
    max_paths: int = 16,
) -> list[list[int]]:
    """BFS returning up to `max_paths` shortest valid paths avoiding `forbidden`."""
    if start in forbidden or goal in forbidden or start == goal:
        return []
    dist: dict[int, int] = {start: 0}
    q = deque([start])
    while q:
        u = q.popleft()
        if u == goal:
            continue
        du = dist[u]
        if goal in dist and du >= dist[goal]:
            continue
        for v in neighbors(u):
            if v in forbidden:
                continue
            if v not in dist:
                dist[v] = du + 1
                q.append(v)
    if goal not in dist:
        return []

    paths: list[list[int]] = []

    def _dfs(cur: int, acc: list[int]) -> None:
        if len(paths) >= max_paths:
            return
        if cur == start:
            paths.append(list(reversed(acc)))
            return
        dc = dist[cur]
        for prev in neighbors(cur):
            if dist.get(prev, -1) == dc - 1:
                acc.append(prev)
                _dfs(prev, acc)
                acc.pop()

    _dfs(goal, [goal])
    return paths


def find_simple_path_of_length(
    start: int,
    goal: int,
    target_len: int,
    forbidden: set[int],
    rng: np.random.Generator,
) -> list[int] | None:
    """Finds a valid simple path of exact state count `target_len` (edges = `target_len - 1`)."""
    if start in forbidden or goal in forbidden:
        return None
    r1, c1 = state_to_rc(start)
    r2, c2 = state_to_rc(goal)
    md = abs(r1 - r2) + abs(c1 - c2)
    need_edges = target_len - 1
    if need_edges < md or (need_edges - md) % 2 != 0:
        return None

    # Randomized DFS with Manhattan pruning (fast for target_len <= 10)
    visited = {start}
    path = [start]
    steps_budget = [250]

    def _dfs(u: int, rem: int) -> bool:
        steps_budget[0] -= 1
        if steps_budget[0] <= 0:
            return False
        if rem == 0:
            return u == goal
        ru, cu = state_to_rc(u)
        if abs(ru - r2) + abs(cu - c2) > rem:
            return False
        nbs = neighbors(u)
        rng.shuffle(nbs)
        for v in nbs:
            if v in forbidden or v in visited:
                continue
            if rem == 1 and v != goal:
                continue
            if rem > 1 and v == goal:
                continue
            visited.add(v)
            path.append(v)
            if _dfs(v, rem - 1):
                return True
            path.pop()
            visited.remove(v)
        return False

    return list(path) if _dfs(start, need_edges) else None


@dataclass
class PlanTask:
    path: list[int]          # one ground-truth valid path of length L (start = path[0], goal = path[-1])
    forbidden: list[int]     # list of forbidden state IDs
    split: str


def verify_plan(pred_states: list[int], start: int, goal: int, forbidden: list[int]) -> dict[str, Any]:
    """Strict external verifier: no teleports, no self-loops, exact start/goal, 0 forbidden."""
    forb_set = set(int(x) for x in forbidden)
    L = len(pred_states)
    assert L >= 2
    start_ok = int(pred_states[0]) == int(start)
    goal_ok = int(pred_states[-1]) == int(goal)
    edge_ok_list = [is_valid_edge(pred_states[t], pred_states[t + 1]) for t in range(L - 1)]
    edges_ok = all(edge_ok_list)
    edge_acc = float(sum(edge_ok_list)) / float(max(1, len(edge_ok_list)))
    forb_hits = sum(1 for s in pred_states if int(s) in forb_set)
    forb_ok = forb_hits == 0
    # Also verify no trivial back-and-forth A -> B -> A oscillation
    no_backtrack = all(pred_states[t] != pred_states[t + 2] for t in range(L - 2))
    exact_valid = bool(start_ok and goal_ok and edges_ok and forb_ok)
    return {
        "exact_valid": exact_valid,
        "exact_simple": bool(exact_valid and no_backtrack),
        "edge_acc": edge_acc,
        "forb_ok": forb_ok,
        "forb_hits": forb_hits,
        "start_ok": start_ok,
        "goal_ok": goal_ok,
    }


def build_datasets(seed: int = 2026) -> dict[str, list[PlanTask]]:
    """
    Constructs strictly separated train/test planning datasets:
      - `train`: `6,000` valid paths of length `L in {3, 4, 5, 6}` with `0` or `1` forbidden state.
      - `T1_ID_Basic`: `256` held-out (start, goal, forbid) tasks of length `4..6`, `0..1` forbid.
      - `T2_Fork_Bimodal`: `128` symmetric diamond tasks (`L=5`, 2x2 diagonal, central blocker ->
        EXACTLY 2 symmetric shortest paths around the blocker!).
      - `T3_OOD_Long`: `256` tasks of length `7..10` (`1` forbidden state, NEVER seen in train!).
      - `T4_OOD_MultiForbid`: `256` tasks of length `6..9` with `2..3` simultaneous blockers
        placed directly on default shortest paths (zero-shot constraint composition!).
    """
    rng = np.random.default_rng(seed)

    # Hold out specific (start, goal) pairs for T1/T2 so ID test truly tests unseen pairs
    def _sample_tasks(
        n_target: int,
        lens: list[int],
        n_forb_choices: list[int],
        split: str,
        exclude_pairs: set[tuple[int, int]] | None = None,
        place_blocker_on_shortest: bool = False,
    ) -> list[PlanTask]:
        tasks: list[PlanTask] = []
        tries = 0
        while len(tasks) < n_target and tries < n_target * 40:
            tries += 1
            L = int(rng.choice(lens))
            s = int(rng.integers(0, N_STATES))
            g = int(rng.integers(0, N_STATES))
            if s == g:
                continue
            if exclude_pairs is not None and (s, g) in exclude_pairs:
                continue
            n_f = int(rng.choice(n_forb_choices))
            forb: set[int] = set()
            if n_f > 0:
                if place_blocker_on_shortest:
                    # Place blockers near the natural shortest corridor to force real detours!
                    base_paths = find_shortest_paths(s, g, set(), max_paths=8)
                    if not base_paths:
                        continue
                    cand_inter = list({x for p in base_paths for x in p[1:-1]})
                    if len(cand_inter) < n_f:
                        continue
                    rng.shuffle(cand_inter)
                    forb = set(int(x) for x in cand_inter[:n_f])
                else:
                    cands = [x for x in range(N_STATES) if x != s and x != g]
                    forb = set(int(x) for x in rng.choice(cands, size=n_f, replace=False))

            # Prefer shortest valid path when length matches, else exact-length simple path
            sp = find_shortest_paths(s, g, forb, max_paths=8)
            if sp and len(sp[0]) == L:
                chosen = sp[int(rng.integers(0, len(sp)))]
            else:
                chosen = find_simple_path_of_length(s, g, L, forb, rng)
            if chosen is None or len(chosen) != L:
                continue
            tasks.append(PlanTask(path=chosen, forbidden=sorted(forb), split=split))
        return tasks

    # 1) T2_Fork_Bimodal: exact symmetric 2x2 detour around central forbidden cell!
    #    For any (r, c) -> (r+2, c+2) with blocker at (r+1, c+1), there are EXACTLY 2
    #    disjoint shortest paths of length 5: via (r, c+1)->(r, c+2)->(r+1, c+2) or
    #    via (r+1, c)->(r+2, c)->(r+2, c+1), whose Euclidean midpoint passes right through (r+1, c+1)!
    t2_tasks: list[PlanTask] = []
    t2_pairs: set[tuple[int, int]] = set()
    for r in range(GRID_H - 2):
        for c in range(GRID_W - 2):
            for (s_rc, g_rc, b_rc) in (
                ((r, c), (r + 2, c + 2), (r + 1, c + 1)),
                ((r + 2, c + 2), (r, c), (r + 1, c + 1)),
                ((r, c + 2), (r + 2, c), (r + 1, c + 1)),
                ((r + 2, c), (r, c + 2), (r + 1, c + 1)),
            ):
                s = rc_to_state(*s_rc)
                g = rc_to_state(*g_rc)
                b = rc_to_state(*b_rc)
                sps = find_shortest_paths(s, g, {b}, max_paths=8)
                assert len(sps) == 2 and all(len(p) == 5 for p in sps)
                t2_tasks.append(PlanTask(path=sps[0], forbidden=[b], split="T2_Fork_Bimodal"))
                t2_pairs.add((s, g))
    # Shuffle deterministically
    perm = rng.permutation(len(t2_tasks))
    t2_tasks = [t2_tasks[int(i)] for i in perm]

    # 2) T1_ID_Basic: unseen (start, goal) pairs of train lengths 4..6
    t1_tasks = _sample_tasks(256, [4, 5, 6], [0, 1], "T1_ID_Basic", exclude_pairs=t2_pairs, place_blocker_on_shortest=True)
    t1_pairs = {(t.path[0], t.path[-1]) for t in t1_tasks}

    # 3) Train: 6,000 tasks of length 3..6 with 0 or 1 forbidden cell (disjoint from T1/T2 pairs!)
    #    Keep ~25% of T2 pairs OUT of train completely so T2 is strictly unseen!
    train_tasks = _sample_tasks(
        6000, [3, 4, 5, 6], [0, 0, 1], "train", exclude_pairs=t2_pairs | t1_pairs, place_blocker_on_shortest=False
    )

    # 4) T3_OOD_Long: lengths 7, 8, 9, 10 (strictly > max train length 6!), 1 blocker
    t3_tasks = _sample_tasks(256, [7, 8, 9, 10], [1], "T3_OOD_Long", place_blocker_on_shortest=True)

    # 5) T4_OOD_MultiForbid: lengths 6..9 with 2 or 3 simultaneous blockers on shortest paths!
    t4_tasks = _sample_tasks(256, [6, 7, 8, 9], [2, 3], "T4_OOD_MultiForbid", place_blocker_on_shortest=True)

    return {
        "train": train_tasks,
        "T1_ID_Basic": t1_tasks,
        "T2_Fork_Bimodal": t2_tasks,
        "T3_OOD_Long": t3_tasks,
        "T4_OOD_MultiForbid": t4_tasks,
    }
