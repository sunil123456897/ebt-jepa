# EBT-JEPA -> Soft VSA / Bochner-FHRR Neuro-Symbolic Reasoning

`v1.0.0` - Research codebase for continuous Vector-Symbolic Algebra (VSA / Bochner-FHRR), dynamically editable episodic memory, neural-guided energy-based CSP/GAP/QAP solving, and zero-token non-autoregressive reasoning pipelines. All benchmark figures below trace directly to immutable JSON logs in [`results/`](results/), including **Phase 18 Brick B v2 & Official OR Benchmarks** ([`results/phase18_brick_b_v2_results.json`](results/phase18_brick_b_v2_results.json)) and the independent **Phase 17 Expert Verification & Falsification Suite** ([`results/phase17_expert_audit_results.json`](results/phase17_expert_audit_results.json)).

## Executive Overview

### What Genuinely Holds Up Under Expert Audit
- **Brick B v2 (`ebt_jepa/ebm_csp.py`, `372,961` params, `cap` + `D_rack`-aware GNN + vectorized GPU 1-opt/2-swap polish + `add_hint` hybrid):** Trained strictly on small synthetic graphs (`N in {10, 12, 14}`, `K in {3..6}`), `NeuralEnergyCSPPlannerV2` generalizes zero-shot to **`N=96` (`6.9x`)**, unseen **`K=8`**, **OR-Library GAP (`60/60` optima verified)**, and **QAPLIB (`9/9` BKS verified)**:
  - On **Phase 17A OOD (`N=24, 32, 48`, 3 seeds)**, `brick_b_v2_m256_pol` hits **`100.0%` feas, `56.55 +/- 0.05`, `35.2 ms`**, beating **`8-worker` OR-Tools CP-SAT `250 ms`** (`57.16`, `265.9 ms`, `68:46, p = 0.0487`) in **`7.6x` less time**.
  - On unseen **`ood_K8_N48`** and **`large_N96_K4`**, `v2+pol` beats **both** `pure_physics+pol` (`24:5, p = 0.000546`; `25:1, p = 8e-7`) and **`8-worker` CP-SAT `250 ms`** (`30:0, p = 0.0` on both).
  - **Matched-total-wall-clock Hybrid (`Brick B v2 -> add_hint -> 8w CP-SAT`)** beats cold `8w CP-SAT` in **7/8** configs (`100 ms` & `250 ms`), including **`30:0` (`p = 0.0`)** on `large_N96_K4` at both budgets (`173.47 -> 155.63`, `165.45 -> 154.32`).
  - Zero-shot **QAPLIB (`9/9` exact permutations)**: `2.75%` mean gap (`83.89 ms`) vs `pure_physics` `3.19%`, SciPy `2opt` (`10` restarts) `5.93%` (`484.48 ms`), and SciPy `faq` (`10` restarts) `8.72%` (`18.45 ms`).
  - Zero-shot **OR-Library GAP (`60/60`)**: `100.0%` feas, `0.258%` mean gap (`max 1.193%`, `39.02 ms`) vs `highs_41ms` `2.704%` (`44:7, p = 1.2e-7`) and `cpsat_8w_41ms` `0.640%` (`max 5.472%`, `50.16 ms`), while `cpsat_8w_250ms` dominates `>=100 ms` (`56/60` opt, `0.014%` gap, `103.96 ms`).
- **Brick B v1 (`ebt_jepa/ebm_csp.py`, `0.34M` GNN + fast `bmm` RMS-momentum IRED):** On OOD `N=24, 32, 48` coupled bin-packing + hard graph coloring + quadratic rack-distance CSP (`150` OOD instances/seed across 3 seeds), `brick_b_neural_ired45` achieves **`99.5% +/- 0.4%` feasibility**, **`58.36 +/- 0.02` soft cost** (`0.727x` planted), and **`16.8 +/- 0.3 ms`**, beating OR-Tools CP-SAT (`250 ms`, `1` CPU worker), SciPy HiGHS MILP (`250 ms`, `1` CPU worker), DSATUR Branch-and-Bound (`41 ms`), CPU Simulated Annealing (`41 ms`), and fixed GPU Gibbs SA (`41 ms`) on every size `N >= 24` (`seed 0` paired wins: `122:22` to `149:1`, all `p = 0.0`).
- **IntraWordByteJL + Bochner-FHRR Phase-Binding & Phase 8A Via Negativa:** Random Fourier Feature phase-binding orthogonalizes negation and role swaps (`raw Qwen3-Emb cos(Q, NOT Q) = +0.8608 -> -0.0404` in Phase 7). On `ProofWriter-510`, replacing Riemannian Hopfield-IRED gradient descent (`113.4-116.9 ms`) with pure Soft VSA Cosine Forward-Chaining (`cosine_fc`, `3.25-3.45 ms`) is **`33-36x` faster** and **`+0.7-0.8 pp` more accurate** (`1.5B: 67.8% vs 67.1%`; `3B: 73.3% vs 72.5%`), matching or edging exact symbolic chaining on identical parses (`1.5B: 67.8% vs 66.5%, p = 0.0156`; `3B: 73.3% vs 72.9%, p = 0.50`).
- **Brick 1 (`ByteSpanVSAEncoder`) Zero Memorization & Brick V (`EditableVSAMemory`) Footprint:** On `ProofWriter Standard` (`n = 276`), replacing all entities/predicates with unseen crypto-tokens yields **`100.0%` (`+0.0 pp` delta)** for both Phase 11 models. After removing dead write-only `_Z_fhrr` in `v1.0.0`, `EditableVSAMemory` stores `10,000` active facts in **`9.85 MB`** (`52.2%` smaller than historical `20.6 MB`) and `50,000` active facts in **`49.26 MB`** (`50.3%` smaller than historical `99.1 MB`), with `compact()` reclaiming tombstone buffers (`9.85 -> 4.93 MB` after deleting `5,000` facts).

### What Expert Falsification Honestly Exposed
- **`RelFOL-OOD-180` was lexically OOD only:** Rewriting the same 180 problems with unseen English syntax (`RelFOL-Para-180`, gold templates `180/180` verified by `Z3`) collapses Phase 15 `Brick 1 v2` from **`100.0% -> 33.3%`** (`-66.7 pp`, McNemar `120:0, p = 0.0`), falling back to all-`Unknown` (`True = 0.0%`, `False = 0.0%`, `Unknown = 100.0%`).
- **Exact `Z3` strictly beats 2-ary VSA on clean FOL strings:** On `FOLIO-203` Gold FOL, `Z3` (`500 ms` timeout, `0` timeouts) hits **`72.9%` in `6.1 ms`** vs `vsa_soft` **`68.0%` (`45.9 ms`, `12:2, p = 0.0129`)** and `vsa_exact` **`67.0%` (`46.2 ms`, `12:0, p = 0.000488`)**. On saved `QLoRA 3B` FOL parses, `Z3` hits **`62.1%` in `5.2 ms`** vs `58.6%` (`28.1-29.0 ms`, `7:0, p = 0.0156`).
- **Zero-weight NLTK `PorterStemmer` beats ByteJL on regular English morphology:** On a de-confounded, zero-pseudo-replication 25-pair unseen morph-drift suite (`neg_ctrl_unknown_pct = 100.0%` for all three), `exact_symbolic_porter` scores **`25/25` (`100.0%`)** vs `brick1_plus_v` **`14/25` (`56.0%`, `0:11, p = 0.000977`)** and raw `exact_symbolic` **`0/25` (`0.0%`)**.
- **`System1NLIClassifier` & `DualProcessVSACore` reality check:** Formerly named `System1LatentEnergy`, System 1 is a standard 3-class supervised `ModernBERT-base` (`149.6M`) NLI classifier trained with cross-entropy that returns negated logits `[-logit_T, -logit_F, -logit_U]`. `DualProcessVSACore` is a 4-model (`~338M`) confidence-gated router that helps on `FOLIO val=60` (`+5.0 pp`), ties on `RelFOL-OOD-180` (`+0.0 pp`), and **hurts vs the best single specialist** on all three held-out/perturbed tests: `FOLIO-203` (**`-4.0 pp`**), `RelFOL-Para-180` (**`-8.9 pp`**), and `ProofWriter-510` (**`-3.3 pp`**).

> **Naming & Via Negativa Note:** The repository keeps its historical name `ebt-jepa` from Phases 1-6 (synthetic-world JEPA encoders and Riemannian Hopfield-IRED GD). In the production `ebt_jepa/` package, no JEPA encoder is used, and the default Horn-DAG solver is zero-weight `cosine_fc` (`backend="hopfield_gd"` remains for legacy ablations).

## Phase 18: Brick B v2 (Universal Scale-Invariant Relaxation, Vectorized Polish, Hybrid CP-SAT & Official OR Benchmarks)

Full run on `NVIDIA GeForce RTX 5060` (`torch 2.11.0.dev20260112+cu130`, `total_elapsed_s = 415.0s`) via [`experiments/phase18_brick_b_v2_or_benchmarks.py`](experiments/phase18_brick_b_v2_or_benchmarks.py), saved to [`results/phase18_brick_b_v2_results.json`](results/phase18_brick_b_v2_results.json).

- **18A - Self-Play Training (`NeuralEnergyCSPPlannerV2`, `372,961` params, `68.9 MB` peak VRAM, `78.1s`):** Trained strictly on `1,200` synthetic instances (`N in {10, 12, 14}`, `K in {3, 4, 5, 6}`, `cap_slack in [1.01, 1.15]`, mixed `linear`/`potts`/`rand_2d` `D_rack`, 25% 2D-weight GAP-like). Self-play target feasibility: **`1198/1200` (`99.8%`)** in `32.8s`; CE: **`1.0584 -> 0.7242`**.
- **18B - Phase 17A OOD (`N = 24, 32, 48`, `n = 150`, `3` seeds) vs `8-worker` OR-Tools CP-SAT:**

| Solver | `Feas %` | `Soft Cost` | `Avg ms` | Seed-0 Paired vs `v2+pol` |
|---|---:|---:|---:|---|
| `brick_b_v1_m64_raw` | `99.5 +/- 0.4` | `58.30 +/- 0.15` | 16.1 | `121:12 (p = 0.0)` |
| `pure_physics_m256_raw` | `100.0 +/- 0.0` | `58.55 +/- 0.06` | 14.7 | (`v2_raw vs phys_raw`: `66:37, p = 0.00554`) |
| `brick_b_v2_m256_raw` | `100.0 +/- 0.0` | `58.02 +/- 0.04` | 16.8 | - |
| `pure_physics_m256_pol` | `100.0 +/- 0.0` | `56.57 +/- 0.04` | 34.8 | `33:42 (p = 0.356)` |
| **`brick_b_v2_m256_pol`** | **`100.0 +/- 0.0`** | **`56.55 +/- 0.05`** | **35.2** | - |
| `cpsat_8w_41ms` *(8 CPU workers)* | `100.0` | `61.50` | 61.7 | `140:3 (p = 0.0)` |
| `cpsat_8w_250ms` *(8 CPU workers)* | `100.0` | `57.16` | 265.9 | `68:46 (p = 0.0487)` |

- **18B - Zero-Shot Hard OOD Stress Regimes (`n = 30`, `3` seeds):**

| Regime | `v2+pol` (`Feas / Soft / ms`) | `phys+pol` (`Feas / Soft / ms`) | `CP-SAT 8w 250ms` | `v2+pol vs phys+pol` / `vs CP-SAT` |
|---|---|---|---|---|
| `tight_slack_1.01_N48` | `100.0% / 78.93 / 39.9` | `100.0% / 79.20 / 38.1` | `100.0% / 80.47 / 269.1` | `15:9 (p=0.307)` / **`24:6 (p=0.00143)`** |
| `dense_hard_deg6.5_N48` | `97.8% / 91.39 / 43.2` | `100.0% / 90.87 / 39.9` | **`100.0% / 89.30 / 279.0`** | `8:8 (p=1.0)` / `7:23 (p=0.00522)` *(CP-SAT wins)* |
| `ood_K8_N48` *(unseen K=8)* | **`100.0% / 55.07 / 44.0`** | `100.0% / 56.10 / 44.2` | `100.0% / 64.15 / 279.9` | **`24:5 (p=0.000546)`** / **`30:0 (p=0.0)`** |
| `large_N96_K4` *(6.9x train)* | **`100.0% / 156.08 / 46.6`** | `100.0% / 158.27 / 45.6` | `100.0% / 164.92 / 279.5` | **`25:1 (p=8e-7)`** / **`30:0 (p=0.0)`** |
| `potts_Drack_N48` | `100.0% / 120.17 / 40.3` | `100.0% / 120.86 / 41.5` | `100.0% / 123.31 / 281.3` | `15:8 (p=0.210)` / **`26:4 (p=5.95e-5)`** |

- **18B - Matched-Total-Wall-Clock Hybrid (`Brick B v2 -> add_hint -> 8w CP-SAT` vs Cold `8w CP-SAT`, `n = 30`, all `100.0%` feas):**

| Regime | Budget | Cold `8w CP-SAT` (`ms`) | Hybrid `v2 + CP-SAT` (`warm + rem`) | Paired Wins (`p`) |
|---|---:|---|---|---|
| `std_N48` | `100 ms` | `82.27` (`124.3`) | **`77.62`** (`122.7 = 44.8 + 77.9`) | **`28:2 (8.7e-7)`** |
| `std_N48` | `250 ms` | `79.52` (`274.0`) | **`77.34`** (`278.6 = 47.3 + 231.3`) | **`25:4 (0.000104)`** |
| `tight_slack_1.01_N48` | `100 ms` | `82.95` (`124.0`) | **`78.75`** (`122.6 = 47.1 + 75.5`) | **`29:1 (6e-8)`** |
| `tight_slack_1.01_N48` | `250 ms` | `80.71` (`272.2`) | **`78.09`** (`278.0 = 48.0 + 230.0`) | **`27:3 (8.43e-6)`** |
| `dense_hard_deg6.5_N48` | `100 ms` | `91.59` (`123.8`) | **`90.29`** (`122.9 = 44.8 + 78.1`) | **`20:8 (0.0357)`** |
| `dense_hard_deg6.5_N48` | `250 ms` | `89.29` (`272.0`) | `88.42` (`278.3 = 45.3 + 233.1`) | `15:8 (0.210)` |
| `large_N96_K4` | `100 ms` | `173.47` (`128.2`) | **`155.63`** (`130.0 = 52.7 + 77.3`) | **`30:0 (0.0)`** |
| `large_N96_K4` | `250 ms` | `165.45` (`279.4`) | **`154.32`** (`278.3 = 48.2 + 230.1`) | **`30:0 (0.0)`** |

- **18C - Official OR-Library GAP (`gap1..gap12`, zero-shot, oracle `60/60` exact vs Beasley optima):**
  - `pure_physics_m256_pol`: **`100.0%` feas, `16/60` opt, `0.24%` gap (`max 1.193%`, `37.27 ms`)**.
  - `brick_b_v2_m256_pol`: **`100.0%` feas, `14/60` opt, `0.258%` gap (`max 1.193%`, `39.02 ms`)** (`v2_pol vs phys_pol`: `6:8, p = 0.791`; `vs highs_41ms`: **`44:7, p = 1.2e-7`**; `vs cpsat_8w_41ms`: `22:22, p = 1.0`).
  - `cpsat_8w_41ms`: `100.0%` feas, `34/60` opt, `0.64%` gap (`max 5.472%`, `50.16 ms`). `highs_41ms`: `85.0%` feas, `16/60` opt, `2.704%` gap (`max 13.833%`, `39.53 ms`).
  - **Honest exact-solver win at `>=100 ms`:** `cpsat_8w_250ms` hits **`100.0%` feas, `56/60` opt, `0.014%` gap (`103.96 ms`)**; `highs_250ms` hits `98.3%` feas, `49/60` opt, `0.151%` gap (`141.69 ms`).
- **18D - Official QAPLIB (`9/9` symmetric instances, zero-shot, oracle `9/9` exact vs Lehigh CORAL `.sln` BKS; all `100.0%` exact permutations):**
  - **`brick_b_v2_qap_m256_pol`**: **`2.75%` mean gap (`83.89 ms`)** (`nug12: 0.0%`, `nug15: 0.17%`, `nug20: 0.16%`, `nug30: 1.14%`, `chr20a: 12.32%`, `kra30a: 2.5%`, `tai20a: 3.11%`, `tai30a: 3.01%`, `sko42: 2.38%`).
  - `pure_physics_qap_m256_pol`: `3.19%` mean gap (`82.43 ms`).
  - `scipy_2opt_10r`: `5.93%` mean gap (`484.48 ms` — `5.8x` slower).
  - `scipy_faq_10r`: `8.72%` mean gap (`18.45 ms` — `4.5x` faster, `3.2x` higher gap). (`bur26a` asymmetric skipped; `esc32a` returned HTTP 404.)

## Phase 17: Independent Expert Audit & Industrial-Solver Benchmarks

Full run on `NVIDIA GeForce RTX 5060` (`torch 2.11.0.dev20260112+cu130`, `total_elapsed_s = 507.0s`) via [`experiments/phase17_expert_audit_suite.py`](experiments/phase17_expert_audit_suite.py), saved to [`results/phase17_expert_audit_results.json`](results/phase17_expert_audit_results.json).

### 17A - Brick B vs Industrial Solvers & 3-Seed Physics Ablation (`N in {12, 24, 32, 48}`, `50`/size, `seeds = [0, 1, 2]`)

OOD aggregate (`N = 24, 32, 48`; `n = 150` per seed; multi-seed values report `mean +/- std`):

| Solver | `OOD Feas %` | `OOD Soft Cost` | `Ratio vs Planted` | `OOD Avg ms` | `N=48 Feas %` | `N=48 Soft` | `N=48 ms` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `ortools_cpsat_41ms` *(1 CPU worker)* | 100.0 | 67.09 | 0.828 | 47.99 | 100.0 | 95.98 | 49.95 |
| `ortools_cpsat_250ms` *(1 CPU worker)* | 100.0 | 62.06 | 0.767 | 257.07 | 100.0 | 88.44 | 259.57 |
| `scipy_highs_milp_41ms` *(1 CPU worker)* | 99.3 | 77.30 | 0.963 | 49.87 | 100.0 | 106.49 | 51.29 |
| `scipy_highs_milp_250ms` *(1 CPU worker)* | 100.0 | 71.79 | 0.890 | 259.26 | 100.0 | 100.04 | 261.82 |
| `dsatur_bnb_41ms` | 100.0 | 62.27 | 0.771 | 41.26 | 100.0 | 87.66 | 41.22 |
| `cpu_sa_41ms` *(3 seeds)* | 99.1 +/- 0.3 | 62.97 +/- 0.19 | 0.785 | 41.5 +/- 0.1 | 98.7 | 87.50 | 41.6 |
| `gpu_gibbs_sa_fixed_41ms` *(3 seeds, Gumbel-max)* | 99.1 +/- 0.3 | 63.49 +/- 0.04 | 0.787 | 43.8 +/- 0.1 | 97.3 | 91.21 | 43.7 |
| `pure_physics_ired12` *(fast `bmm`, 3 seeds)* | 82.7 +/- 1.4 | 64.10 +/- 0.11 | 0.812 | 4.5 +/- 0.1 | 74.0 | 93.10 | 4.5 |
| `brick_b_neural_ired12` *(0.34M GNN, 3 seeds)* | 92.9 +/- 1.0 | 61.58 +/- 0.41 | 0.774 | 6.2 +/- 0.1 | 89.3 | 85.94 | 6.3 |
| `pure_physics_ired45` *(fast `bmm`, 3 seeds)* | 98.4 +/- 0.8 | 58.55 +/- 0.29 | 0.733 | 15.1 +/- 0.3 | 96.0 | 81.60 | 15.2 |
| **`brick_b_neural_ired45` *(0.34M GNN, 3 seeds)*** | **99.5 +/- 0.4** | **58.36 +/- 0.02** | **0.727** | **16.8 +/- 0.3** | **100.0** | **80.16** | **17.0** |

- **Gap vs `ortools_cpsat_250ms`** (`OPTIMAL` on `50/50` at `N=12`; `FEASIBLE` only, `0/50 OPTIMAL`, at `N=24, 32, 48`): `brick_b_neural_ired45` (`seed 0`) is `+0.48%` at `N=12` (`pure_physics_ired45`: `+0.17%`), and lower cost than CP-SAT 250ms by **`-1.03%` (`N=24`)**, **`-4.51%` (`N=32`)**, and **`-9.37%` (`N=48`)** (`pure_physics_ired45`: `-1.07% / -4.05% / -8.13%`).
- **Paired OOD significance:** Unifying `bmm` cut `pure_physics_ired45` from `50.13 ms` (Phase 13 `einsum`) to `15.10 ms` (`3.3x`). Pooled across 3 seeds (`n = 450` OOD): `neural12 vs physics12` feas **`51:5` (`p = 0.0`)**, better **`354:43` (`p = 0.0`)**; `neural45 vs physics45` feas `6:1` (`p = 0.125`), better **`178:112` (`p = 0.000127`)**. On `seed 0` (`n = 150` OOD), `brick_b_neural_ired45` beats every baseline (`cpsat41 146:3`, `cpsat250 122:22`, `highs41 149:1`, `highs250 148:2`, `gpu_gibbs_fixed 134:16`, `cpu_sa41 139:10`, `dsatur41 123:23`, all `p = 0.0`). Caveat: CP-SAT and HiGHS used `1` CPU worker with linearized `d_uv` distance encoding; GPU solvers ran on RTX 5060.

### 17B - `RelFOL-Para-180` Syntactic Paraphrase Perturbation (`n = 180`, Gold Templates `180/180` Verified by `Z3`)

- `Brick 1 v2` on `RelFOL-OOD-180` (template-matched, lexical OOD only): **`100.0%`** across all 6 categories (`33.8 ms`).
- `Brick 1 v2` on `RelFOL-Para-180` (passive voice, `"Whenever..."`, `"Not a single..."`, `"It is the case that..."`): **`33.3%`** across all 6 categories (`45.0 ms`; **`-66.7 pp` drop**, McNemar **`120:0, p = 0.0`**). Answer breakdown: `True = 0.0%`, `False = 0.0%`, `Unknown = 100.0%`. Failure traces confirm severe slot corruption (e.g., `"It is the case that Vortx-31 is drelous."` -> `∃x Case(x, vortx_31)`).

### 17C - Brick V RAM Savings, De-confounded 5-Spec Suite & 25-Pair `PorterStemmer` Audit

- **Memory footprint after `_Z_fhrr` removal (`has_dead_z_fhrr_attr = false`, `1,033 B/active fact`):**
  - `N = 10,000`: **`9.85 MB`** (vs historical `20.6 MB`, **`52.2%` savings**). `compact()` after `5,000` tombstones: **`9.85 -> 4.93 MB`** (`removed_tombstones = 5000`, `active_after = 5000`).
  - `N = 50,000`: **`49.26 MB`** (vs historical `99.1 MB`, **`50.3%` savings**).
- **De-confounded Suite 2 (`N = 10,000` raw text, `seeds = [12345..12349]`, all 5 `CHAIN_SPECS`, `n = 30` queries):**
  - `brick1_plus_v`: **`90.0%`** (`Morph_Drift_Query = 40.0%`, specs 0 and 4 pass only).
  - `exact_symbolic`: **`83.3%`** (`Morph_Drift_Query = 0.0%`).
  - `exact_symbolic_porter`: **`100.0%`** (`Morph_Drift_Query = 100.0%`).
- **Disjoint 25-pair unseen morph-drift suite (`n = 25`, zero pseudo-replication, `neg_ctrl_unknown_pct = 100.0%` for all 3):**
  - `brick1_plus_v`: **`14/25` (`56.0%`)**
  - `exact_symbolic`: **`0/25` (`0.0%`)** (`brick1_v_vs_exact`: `14:0, p = 0.00012207`)
  - `exact_symbolic_porter`: **`25/25` (`100.0%`)** (`brick1_v_vs_porter`: **`0:11, p = 0.00097656`**; `porter_vs_exact`: `25:0, p = 6e-08`)

### 17D - Exact `Z3` Theorem Prover vs 2-ary VSA (`FOLIO-203`, `timeout = 500 ms`, `contra_cos_threshold = 0.98`)

Both `gold_fol_folio` and `qlora_3b_fol_folio` ran with `tau_val60 = -8.7` (in `results/phase17_expert_audit_results.json`) and `contra_cos_threshold = 0.98` (matching `results/phase10_relational_folio_results.json` and `experiments/phase17_expert_audit_suite.py`; `cos_threshold = 0.88`).

| Split (`n = 203`) | Solver | Overall | `True / False / Unknown` | `Avg ms` | `Timeouts` | `Base Incons` | `Parse OK %` | Agree w/ `Z3` | McNemar vs `Z3` |
|---|---|---:|---|---:|---:|---:|---:|---:|---|
| Gold FOL | `Z3` | **72.9%** | `61.1 / 56.5 / 100.0%` | **6.1** | 0 | 4 | 97.5 | - | - |
| Gold FOL | `vsa_soft` | 68.0% | `56.9 / 46.8 / 98.6%` | 45.9 | - | 4 | 97.5 | 92.1% | `12:2 (p = 0.0129)` |
| Gold FOL | `vsa_exact` | 67.0% | `55.6 / 45.2 / 98.6%` | 46.2 | - | 4 | 97.5 | 93.1% | `12:0 (p = 0.000488)` |
| `QLoRA 3B` FOL | `Z3` | **62.1%** | `50.0 / 38.7 / 95.7%` | **5.2** | 0 | 4 | 99.0 | - | - |
| `QLoRA 3B` FOL | `vsa_soft` | 58.6% | `43.1 / 35.5 / 95.7%` | 29.0 | - | 4 | 99.0 | 96.6% | `7:0 (p = 0.0156)` |
| `QLoRA 3B` FOL | `vsa_exact` | 58.6% | `43.1 / 35.5 / 95.7%` | 28.1 | - | 4 | 99.0 | 96.6% | `7:0 (p = 0.0156)` |

- **Adversarial soundness suite (9 entailment cases + 1 parser test):** `Z3` **`9/9`**, `vsa_soft` **`8/9`**, `vsa_exact` **`8/9`**, parser soundness **`PASS`** (`junk_is_none = true`, `a != b` -> `FolLit(pred='__eq__', args=('a', 'b'), pol=1)`, Cyrillic `FolLit(pred='mentors', args=('zorv_9x', 'ксенон_77'), pol=0)`). Lone VSA miss: `quant_duality` (`∀x ∃y R(x,y) |- ∀x ¬∀y ¬R(x,y)` returns `Unknown` under single-round Herbrand grounding). Note: `vsa_exact vs vsa_soft` on Gold FOL is `0:2 (p = 0.5)` and `0:0 (p = 1.0)` on QLoRA FOL, showing FHRR soft noise is not the primary accuracy bottleneck.

### 17E - Single-Pass Forward-Hook Verification & Per-Benchmark `DualProcessVSACore` Breakdown

Verified with PyTorch `register_forward_hook`: **`single_pass_verified = true`**, `global_max_hook_calls = {'brick1_rel': 1, 'brick1_horn': 1, 'whole_story': 1, 'system1': 1}`. System 1 class: `System1NLIClassifier`.

| Benchmark (`n`) | `System 1 Only` (`ms`) | `System 2 Only` (`ms`) | `Dual S2->S1` (`ms`) | `Dual - Max Single` | `S2 Fired` (`Prec %`) | McNemar `Dual vs S1` / `Dual vs S2` |
|---|---:|---:|---:|---:|---:|---|
| `folio_val_60` (`60`) | 63.3% (16.1) | 50.0% (85.3) | **68.3%** (96.5) | **`+5.0 pp`** | 10 (100.0%) | `3:0 (p=0.25)` / `18:7 (p=0.043)` |
| `folio_203` (`203`) | **70.0%** (15.4) | 38.4% (75.6) | 66.0% (89.4) | **`-4.0 pp`** | 40 (52.5%) | `5:13 (p=0.096)` / `70:14 (p=0.0)` |
| `relfol_ood_180` (`180`) | 54.4% (14.9) | **100.0%** (20.8) | **100.0%** (20.9) | `+0.0 pp` | 180 (100.0%) | `82:0 (p=0.0)` / `0:0 (p=1.0)` |
| `relfol_para_180` (`180`) | **72.8%** (15.3) | 40.6% (54.0) | 63.9% (68.1) | **`-8.9 pp`** | 42 (50.0%) | `4:20 (p=0.0015)` / `70:28 (p=2.64e-05)` |
| `proofwriter_510` (`510`) | 41.2% (15.5) | **75.1%** (48.4) | 71.8% (52.9) | **`-3.3 pp`** | 387 (81.1%) | `214:58 (p=0.0)` / `4:21 (p=0.00091)` |

Routing cuts single-pass `Dual` latency vs Phase 16B on `relfol_ood_180` (`24.9 -> 20.9 ms`) and `proofwriter_510` (`56.8 -> 52.9 ms`), while weighted 3-benchmark average (`FOLIO-203` + `RelFOL-OOD-180` + `ProofWriter-510`, `893` Qs) drops `57.3 -> 54.7 ms`. On `folio_203` and `relfol_para_180`, System 2 gates fire at only `50.0-52.5%` precision; on `proofwriter_510`, System 1 fallback degrades `Standard` from `89.5%` to `82.2%`.

## v1.0.0 Engineering & Soundness Fixes

1. **`ebt_jepa/relational_fol.py`:** Parameterized Skolemization (`__sk{k}(v1,...)__` substituted during grounding so `∀x ∃y Loves(x, y)` no longer proves `∃y ∀x Loves(x, y)`), real-first constant sorting before `[:max_entities]`, `!=` -> `≠` normalization before `!` -> `¬`, Cyrillic (`\u0400-\u04FF`) and `.` tokenization, trailing-token rejection in `_FolParser.parse`, and `mode="soft_vsa" | "exact"` in `_check_unsat_vsa` and `score_relational_fol_vsa`.
2. **`ebt_jepa/hopfield_dag.py` & `ebt_jepa/grounding.py` & `ebt_jepa/fhrr.py`:** Consistency Guard now executes before `up_cos >= 0.96` (`method="base_inconsistent_guard"`); non-`direct_fc` methods clear `steps=[]` and `depth=0`; `HopfieldHornDAGPlanner.plan` accepts `seed`; `parse_atom` flips polarity (`pol = 1 - pol`) for double negation and strips `cannot `; duplicate-premise rules emit `TRUE_ATOM` instead of being dropped; `numpy` removed from `hopfield_dag.py` and `fhrr.py` (Bochner/FHRR RFF docstring corrected).
3. **`ebt_jepa/vsa_memory.py` & `ebt_jepa/unified_core.py`:** Removed write-only `_Z_fhrr` (~50% RAM cut), fixed `retract_rule_vec` to match premises without replacement (`used: set[int]`), rejected empty `premises=[]` in `insert_rule_vec`, removed raw-query self-anchoring in `query_vec` unless anchors are empty, added public `active_entity_mask(...)` and `compact()`, and guarded `N == 0 or K == 0` in `deduce_forbidden_matrix`.
4. **`ebt_jepa/ebm_csp.py`:** Unified `_physics_ired_unroll(...)` (`bmm`/`matmul`, zero `einsum`), added `seed` (`torch.Generator`) to `forward_unroll`, `solve`, and `solve_csp_physics_ired`, guarded `std < 1e-6` / NaN scaling, and corrected docstrings (RMS-normalized heavy-ball momentum + weight decay, `init_net`-only GNN with deprecated `d_step` no-op, L1 capacity check vs L2 smooth barrier gradient).
5. **`ebt_jepa/slot_encoder.py`, `relational_slot_encoder.py`, `whole_story_fol_encoder.py`, `dual_process.py`, `__init__.py`:** Extracted single-pass `decode_vector_slots_from_outputs` and `decode_relational_from_outputs`, removed dead `w2v` block, added `_MORPH_EXCEPTIONS` in `_norm_morph_word`, exposed `truncated` and `parse_conf_active_min` alongside legacy `parse_conf`, renamed `System1NLIClassifier` (alias `System1LatentEnergy`), eliminated double forward passes and `(max_words, max_word_bytes)` mismatch in `DualProcessVSACore`, and removed unused imports.
6. **`ebt_jepa/pipeline.py`:** Fixed `torch.device(self.device).type == "cuda"`, lazy-initialized `self.planner` only for `backend="hopfield_gd"`, added `_hf_dtype_kwargs(dtype)` for `transformers <4.56` (`torch_dtype`) and `>=4.56` (`dtype`), and added simultaneous contradiction guard (`eq <= tau and enq <= tau and abs(eq - enq) <= 1e-4` -> `answer="Unknown", contradiction=True, proof=[]`; widened from `1e-6` to `1e-4` for fp32 rounding near `-10.0`).
7. **Packaging, CLI, CI & Tests:** Zero `numpy` imports remain in `ebt_jepa/`; `pyproject.toml` (`v1.0.0`) requires only `torch>=2.2` with extras `qwen`, `audit`, `dev` and `[project.scripts] ebt-jepa = "ebt_jepa.cli:main"`; CLI moved to `ebt_jepa/cli.py` with thin `solve.py` wrapper, UTF-8 `stdout`/`stderr` reconfiguration on Windows without `-X utf8`, `--fol-demo`, `--csp-demo`, `--seed`, and explicit `--allow-random-weights` guard on `--unified-demo`; `.github/workflows/ci.yml` runs bare `pytest -v`, `ebt-jepa --demo --json --device cpu`, and `python solve.py --demo --json --device cpu`; `pythonpath = ["."]` enables bare `pytest -v` (**`25 passed`**, exit `0` on CPU).

## Core Architecture (Horn-DAG & Phase-Binding)

```text
Free-form Text (System-1)        Continuous VSA Geometry             Soft VSA System-2 (<3.5 ms/task)
-------------------------        -----------------------             --------------------------------
1-sentence local parser     -->  Slot Embeddings (Byte-JL or    -->  Cosine Forward-Chaining (S^{D-1})
(Qwen2.5-1.5B / 3B,              Qwen3-Embedding-0.6B)               - Soft cosine unification (cos >= 0.88)
 ByteSpanVSAEncoder,                   |                             - Full topological DAG proof trace
 or canonical FACT/RULE)         1-Step Episodic Hopfield Cleanup    - Forbidden-state barriers
                                 (mean-shift snap on episode vocab)  - Atomic Q AND implicative (P => Q)
                                       |                             - Calibrated OWA True / False / Unknown
                                 Bochner / FHRR Phase-Binding        (Optional: backend="hopfield_gd" legacy)
                                 cos(Q, NOT Q): +0.8608 -> -0.0404
```

## Phase 16 - Dual-Process 0%-AR-LLM Router (`System 2` + `System 1`, `0` tokens)

All numbers below come directly from [`results/phase16b_dual_process_results.json`](results/phase16b_dual_process_results.json) and [`results/phase16_whole_story_non_ar_folio_results.json`](results/phase16_whole_story_non_ar_folio_results.json), alongside Phase 17E single-pass re-measurements.

1. **Phase 16A - `WholeStoryFOLEncoder` ([`ebt_jepa/whole_story_fol_encoder.py`](ebt_jepa/whole_story_fol_encoder.py)):** Single bidirectional `answerdotai/ModernBERT-base` pass (`155,911,748` params, `995.0s` train, `3,984.0 MB` peak VRAM, `0` tokens). On `val_calibration` (`n = 60`, `theta_pred = 0.4`, `theta_const = 0.6`, `tau = -8.7`), accuracy is **`45.0%`** (`False 15.0 / True 35.0 / Unknown 85.0`, `67.9 ms`). On official `FOLIO-203`, coreference hits **`40.9%`** (`65.9 ms`, `parse_ok = 100.0%`, `False 16.1 / True 18.1 / Unknown 87.0`) vs raw-span ablation **`36.0%`** (`71.3 ms`, `17:7, p = 0.0639`). On `RelFOL-OOD-180`, it reaches **`86.1%`** (`41.7 ms`, `True = 98.3%`, `False = 98.3%`, **`Unknown = 61.7%`**; `Binary_RoleSwap 93.3%`, `Existential_Witness 66.7%`, `MultiQuant_AllXY 100.0%`, `Negated_Universal_No 100.0%`, `Universal_2ary_Chain 66.7%`, `XOR_Disjunction_Refute 90.0%`). Caveat: while `load_clean_splits()` asserts zero exact story-premise overlap between `clean_train`, `val=60`, and `test=203`, `val=60` shares Wikipedia FOLIO domain concepts and was used for checkpoint and threshold selection.
2. **Phase 16B - `DualProcessVSACore` ([`ebt_jepa/dual_process.py`](ebt_jepa/dual_process.py)):** Pairs the 3 System 2 encoders (`16.69M` + `16.08M` + `155.9M`) with **`System1NLIClassifier`** (formerly `System1LatentEnergy`, `ModernBERT-base` `149,607,172` params, `90,000` `all-nli` pairs -> `88.2%` dev, `929` `FOLIO clean_train` rows -> `63.3%` `val=60`, `396.1s`, `5,404.8 MB` peak VRAM). Note: thresholds in `DualProcessThresholds` (`tau_rel_complete = 0.99`, `tau_rel_vsa = -8.7`, `tau_horn_complete = 0.995`, `tau_horn_conf = 0.96`, `tau_horn_vsa = -9.5`, `tau_horn_complete_vsa = -9.2`, `tau_horn_margin = 1.5`, `tau_ws_conf = 0.92`, `tau_ws_vsa = -8.7`, `tau_ws_margin = 1.0`, `theta_ws_pred = 0.5`, `theta_ws_const = 0.5`) are **hardcoded** dataclass defaults in `ebt_jepa/dual_process.py` (not auto-calibrated by `phase16b_dual_process_vsa_system1.py`).

### Logged Comparison Across Original 3 Benchmarks (`893` Total Questions, `0` Generated Tokens for Phase 16B/17E)

| System (`0` tok for S1 / S2 / Dual) | `FOLIO-203` *(Human)* | `RelFOL-OOD-180` *(Lex OOD)* | `ProofWriter-510` *(Std/Nat/Birds)* | **3-Bench Macro** | **Pooled-893** | `Avg ms` *(16B / 17E)* | `tok` |
|---|---:|---:|---:|---:|---:|---:|---:|
| *(AR-LLM ref)* `Qwen2.5-3B CoT` *(4-shot / 2-shot)* | 62.1% | 72.2% | 51.0% | 61.8% | - | `475.4-666.7` | `50.0-59.4` |
| *(AR-LLM ref)* `Phase 10 QLoRA 3B + 2-ary VSA` | 58.6% | - | - | - | - | `827.1` | `53.5` |
| `System 1 Only` (`System1NLIClassifier`, `149.6M`) | **70.0%** *(T 68.1 / F 67.7 / U 73.9)* | 54.4% *(XOR 30.0%, ∃x 36.7%)* | 41.2% *(Nat 14.7%, Std 48.2%)* | 55.2% | 50.4% *(450/893)* | `14.6 / 15.4` | 0.0 |
| `System 2 Only` (Formal VSA Suite) | 38.4% *(val60 50.0%, prec 100.0%)* | **100.0%** *(180/180)* | **75.1%** *(Std 89.5%, Birds 63.3%)* | 71.2% | 71.8% *(641/893)* | `52.3 / 49.0` | 0.0 |
| `Dual S2 -> S1` (`DualProcessVSACore`, `~338M`) | 66.0% *(val60 68.3%, prec 52.5%)* | **100.0%** *(180/180)* | 71.8% *(Std 82.2%, Nat 56.6%)* | **79.3%** | **76.1%** *(680/893)* | `57.3 / 54.7` | 0.0 |

Reference `Qwen2.5-3B CoT` sources: `ProofWriter-510` = `475.4 ms / 50.0 tok` ([`phase8a_fair_audit_results.json`](results/phase8a_fair_audit_results.json)); `FOLIO-203` = `574.1 ms / 59.4 tok` ([`phase9_disjunctive_boundary_results.json`](results/phase9_disjunctive_boundary_results.json)); `RelFOL-OOD-180` = `666.7 ms / 59.3 tok` ([`phase15_brick1_v2_relational_fol_results.json`](results/phase15_brick1_v2_relational_fol_results.json)).

Note on `FOLIO-203`: `Dual` trails `System 1 Only` (`66.0% vs 70.0%`, `5:13, p = 0.09625`). Note on `ProofWriter-510`: `Dual` trails `System 2 Only` (`71.8% vs 75.1%`, `4:21, p = 0.00091`). Note on `RelFOL-Para-180` (added in Phase 17E): `Dual` trails `System 1 Only` (`63.9% vs 72.8%`, `4:20, p = 0.00154`).

## Phase 15 - Brick 1 v2: `16.69M` `RelationalFOLSpanEncoder` (`0` tokens)

From [`results/phase15_brick1_v2_relational_fol_results.json`](results/phase15_brick1_v2_relational_fol_results.json) (`16,693,405` params, `706.6 MB` peak VRAM, `462.5s` train):

- **`RelFOL-OOD-180` (lexical OOD only; see Phase 17B for syntactic collapse to `33.3%`):** `Brick 1 v2` **`100.0%`** (`40.2 ms`, `0.0 tok`) vs `Qwen2.5-3B CoT (2-shot)` **`72.2%`** (`666.7 ms`, `59.3 tok`; `50:0, p = 0.0`).
- **Official `FOLIO-203`:** `ByteJL` **`35.0%`** (`48.4 ms`, `T 4.2 / F 1.6 / U 97.1%`, `parse_ok 100.0%`), `Qwen3-Emb cleanup` **`36.5%`** (`78.9 ms`, `T 12.5 / F 3.2 / U 91.3%`, `parse_ok 100.0%`), vs Phase 10 `QLoRA 3B` `58.6%` (`827.1 ms`, `53.5 tok`) and Gold FOL `Z3` `72.9%` (`6.1 ms`, Phase 17D) / 2-ary VSA `71.9%` (`47.7 ms`, Phase 10) / `68.0%` (`45.9 ms`, Phase 17D).

## Phase 14 - Unified 0%-LLM Cognitive Core (`16.42M`: Bricks 1 + V + B)

From [`results/phase14_unified_zero_llm_core_results.json`](results/phase14_unified_zero_llm_core_results.json) (`16,419,399` params = `16,083,590` Brick 1 + `335,809` Brick B). Note: historical RAM figure `19.62 MB` predates `v1.0.0` removal of `_Z_fhrr` (now `9.85 MB` @ 10K in Phase 17C).

### Suite 1 - `n = 40` T1/T2 Checkpoints (`N_tasks in {8, 12}` + `40` distractors)

| System | `Policy Exact` *(F1)* | `E2E Feas` *(T1 / T2)* | `Feas Soft Cost` | `ms/cycle` | `tok` | McNemar vs Unified |
|---|---:|---:|---:|---:|---:|---|
| `Qwen2.5-3B-Instruct (1-shot CoT)` | 0.0% *(0.239)* | 0.0% *(0% / 0%)* | - | 5,886.2 | 82.0 | `40:0 (p = 0.0)` |
| `Ablation: No Brick B (Greedy)` | 100.0% *(1.0)* | 0.0% *(0% / 0%)* | - | 177.3 | 0.0 | `40:0 (p = 0.0)` |
| `Ablation: No Bricks 1+V (Blind EBM)` | 0.0% *(0.0)* | 5.0% *(5% / 5%)* | 17.92 | 16.4 | 0.0 | `38:0 (p = 0.0)` |
| `Ablation: Frozen Memory (No T2 Edit)` | 50.0% *(0.786)* | 70.0% *(100% / 40%)* | 17.94 | 190.0 | 0.0 | `12:0 (p = 0.00049)` |
| **`Unified 0%-LLM Core (Bricks 1+V+B)`** | **100.0%** *(1.0)* | **100.0%** *(100% / 100%)* | **17.12** *(T1 17.28 / T2 16.95)* | **194.2** | **0.0** | `Rollback = 100.0%` |

### Suite 2 - OOD Scale Stress Test (`N_tasks = 24, 32` inside `10,000`-fact memory, `n = 40`)

| Scale *(historical RAM `19.62 MB` pre-`_Z_fhrr`-removal)* | `Policy Exact` | `E2E Feas` *(T1 / T2)* | `Soft Cost` | `Avg Total ms` | Pooled Breakdown & Edits |
|---|---:|---:|---:|---:|---|
| `OOD N_tasks = 24` (`n = 20`) | **100.0%** | **100.0%** *(100% / 100%)* | 37.88 | `524.5` *(T1 487.4 / T2 561.7)* | Pooled `n = 40`: `608.2 ms` total |
| `OOD N_tasks = 32` (`n = 20`) | **100.0%** | **100.0%** *(100% / 100%)* | 50.01 | `691.8` *(T1 639.3 / T2 744.3)* | `590.5 ms` deduct / `17.4 ms` EBM; `24.99 ms` edit / `0.123 ms` rollback (`100.0%`) |

## Phase 13 - Brick B: Historical Log & Audit Caveats

From [`results/phase13_brick_b_neural_ired_csp_results.json`](results/phase13_brick_b_neural_ired_csp_results.json) (`335,809` params, `51.9 MB` peak train VRAM, `25.1s` train on `N in {10, 12, 14}`). Historical OOD (`n = 150`, `N = 24, 32, 48`): `neural_amort_ired45_raw` `100.0%` (`58.38`, `40.93 ms`), `pure_physics_ired45_raw` `98.7%` (`58.53`, `50.13 ms`), `neural_amort_ired12_raw` `92.7%` (`61.89`, `13.98 ms`), `pure_physics_ired12_raw` `80.7%` (`63.78`, `10.77 ms`), `classical_dsatur_bnb_25ms` `100.0%` (`62.66`, `25.25 ms`), `gpu_parallel_gibbs_sa` `100.0%` (`63.76`, `124.68 ms`), `classical_sa_cpu_25ms` `98.0%` (`64.00`, `25.50 ms`), `classical_min_conflicts_25ms` `65.3%` (`68.61`, `28.84 ms`), `ar_transformer_bon32` `0.0%` (`97.54 ms`), `ar_transformer_greedy` `0.0%` (`77.29 ms`), `cosine_fc_horn_only` `0.0%` (`0.14 ms`). Natural-language subset (`n = 45`): `Brick B` `100.0%` (`20.90`, `40.78 ms`) vs `Qwen2.5-3B` `0.0%` (`17,780.28 ms`, `160.0 tok`, `45:0`).

**Historical Caveats (all fixed/re-measured in Phase 17A):**
1. CPU classical baselines had a **`25 ms` budget** while GPU `Brick B-45` ran **`41 ms`**.
2. `AR-CSP-Transformer` used absolute learned `pos_emb` (`nn.Embedding(max_n, d_model)`), handicapping zero-shot `N > 14` transfer.
3. `Qwen2.5-3B` NL-CSP generation hit a hard **`max_new_tokens=160`** truncation cap (`avg_tok_per_task = 160.0`).
4. `pure_physics_ired45_raw` (`50.13 ms`) suffered an **`einsum` timing artifact** relative to the GNN path (`40.93 ms`).

## Phase 12 - Brick V: Historical Log & Audit Caveats

From [`results/phase12_brick_v_editable_vsa_memory_results.json`](results/phase12_brick_v_editable_vsa_memory_results.json). Suite 1 (`n = 108` across `N = 50, 200, 10,000`): `brick1_plus_brick_v_zero_llm` **`91.7%`** (`Morph_Drift_Query = 50.0%`, `13.34 ms`), `exact_symbolic_datalog` **`83.3%`** (`0.0%` morph, `0.12 ms`, `9:0, p = 0.0039`), `qwen3b_rag_oraclerules_top12_cot` `63.9%` (`2,727.37 ms`, `50.1 tok`, `33:3`), `qwen3b_rag_fullkb_top16_cot` `34.3%` (`2,414.74 ms`, `44.4 tok`), `qwen3b_fullctx_cot_2shot` `29.2%` (`n = 72`, `3,542.06 ms`, `48.8 tok`), `qwen3b_fullctx_direct_2shot` `13.9%` (`n = 72`, `1,055.52 ms`, `2.0 tok`). Suite 2 (`100 -> 50,000` active facts + `500` rules, historical pre-`_Z_fhrr`-removal RAM): `100.0%` accuracy at `50,001` facts (`7.69 ms`, `0.062 ms` rollback, `99.08 MB` vs `17,578.1 MB` est. KV cache, `177x` smaller); raw English `10,009` sents (`19.15s`, `6.89 ms` edit, `14.48 ms` query, `19.64 MB`). Suite 3 real `ProofWriter` in `10,000`-haystack (`n = 100`): **`99.0%`** (`Standard = 98.5%`, `BirdsElec_OOD = 100.0%`, `17.75 ms`, `3.29` avg cone facts, `7/7` counterfactual checks).

**Historical Caveats (resolved in Phase 17C):** Suite 1 repeated only **`5` `CHAIN_SPECS`** across scales, and Suite 2 raw-text `seed % 5 == 0` selected only `CHAIN_SPECS[0]`. See Phase 17C for de-confounded 5-spec results, the disjoint 25-pair `PorterStemmer` comparison (`25/25 vs 14/25`), and v1.0.0 halved RAM (`9.85 MB` @ 10K, `49.26 MB` @ 50K).

## Phase 11 - Brick 1 (`ByteSpanVSAEncoder`) on `ProofWriter-510`

From [`results/phase11_brick1_zero_llm_results.json`](results/phase11_brick1_zero_llm_results.json) (`16,083,590` params, `0%` LLM, `0` tokens):

| System (`test n = 510`) | Overall | `Standard` | `Random-OOD-Swap` *(n=276)* | `BirdsElec_OOD` | `NatLang` | `Unknown` | `ms/task` | `tok/task` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Qwen2.5-3B CoT (4-shot, NF4)` | 51.0% | 47.1% | - | 63.3% | 50.0% | 27.1% | 475.4 | 50.0 |
| `Qwen2.5-3B + Soft VSA Cosine-FC` | 73.3% | 92.4% | - | 100.0% | 15.4% | 97.6% | 1,469.1 | 108.9 |
| **`Brick1 ZeroShot` (Std-only + Lexical OOD)** | **76.9%** | **100.0%** | **100.0%** *(+0.0 pp)* | **100.0%** | 13.2% | **100.0%** | **20.0** | **0.0** |
| **`Brick1 MultiStyle` (Std+NatLang + Lexical OOD)** | **82.4%** | **100.0%** | **100.0%** *(+0.0 pp)* | 63.3% | **60.3%** | **100.0%** | **20.3** | **0.0** |

`Brick1 ZeroShot` beats `Qwen2.5-3B 4-shot CoT` (`195:63, p = 0.0`, `186x` smaller, `24x` faster); `Brick1 MultiStyle` beats it (`207:47, p = 0.0`). Caveat: mixing `NatLang` prose lowered `BirdsElec_OOD` from `100.0%` to `63.3%`.

## Phase 8A, 9 & 10 - `ProofWriter-510` & `FOLIO-203`

From [`results/phase8a_fair_audit_results.json`](results/phase8a_fair_audit_results.json), [`results/phase9_disjunctive_boundary_results.json`](results/phase9_disjunctive_boundary_results.json), and [`results/phase10_relational_folio_results.json`](results/phase10_relational_folio_results.json).

- **Phase 8A (`ProofWriter-510`, `170T / 170F / 170U`, `228` unique theories):**
  - `1.5B Cosine-FC`: **`67.8%`** (`Sys2 = 3.25 ms`, `107.3` per-theory amort / `234.3` unamort tok) vs `1.5B Hopfield-GD` `67.1%` (`116.9 ms`), `1.5B Symbolic` `66.5%` (`7:0, p = 0.0156`), `1.5B CoT 4-shot` `48.4%` (`189:90, p = 0.0`).
  - `3B Cosine-FC`: **`73.3%`** (`Sys2 = 3.45 ms`, `108.9` per-theory amort / `240.5` unamort tok, `Standard 92.4%`, `BirdsElec_OOD 100.0%`, `NatLang 15.4%`, `Unknown 97.6%`) vs `3B Hopfield-GD` `72.5%` (`113.4 ms`), `3B Symbolic` `72.9%` (`2:0, p = 0.50`), `3B CoT 4-shot` `51.0%` (`188:74, p = 0.0`, `475.4 ms`, `50.0 tok`).
- **Phase 9 (`FOLIO-203` isolation & `NatLang-136`):** `88.2%` of `FOLIO-203` uses binary/n-ary predicates (`50.2%` `∃`, `33.5%` `XOR`, `27.1%` `OR`, only `24/203` unary). `Phase 9A` unary disjunctive VSA lifted `FOLIO-203` from `36.0%` (`Phase 8B`) to `42.4%` (`1,912.5 ms`, `174.7` unamort tok); `Gold unary (n=24)` hit `75.0%`. `Phase 9C` asymmetric short-attractor cleanup lifted `NatLang-136` `38.2% -> 44.1%` (`8:0, p = 0.007812`, `0` extra tok, `5.3 ms`).
- **Phase 10 (`FOLIO-203`, `QLoRA 3B` + 2-ary VSA):** **`"label-free"` clarification:** training used **zero `True/False/Unknown` entailment labels**, while being **supervised on human `(English -> Gold FOL)` translation pairs** from `FOLIO clean_train` (`318` stories). `3b_qlora_vsa_bytejl` hit **`58.6%`** (`Unknown = 95.7%`, `827.1 ms`, `Sys2 = 27.6 ms`, `53.5` per-story amort / `124.5` unamort tok, `contra_cos_threshold = 0.98`, `tau = -8.725`) vs `Qwen2.5-3B CoT 4-shot` `62.1%` (`574.1 ms`, `59.4 tok`, `56:63, p = 0.5825`). `3b_qlora_vsa_qwen3emb` hit `56.2%` (`tau = -7.593`). Gold FOL 2-ary VSA hit `71.9%` (`bytejl`, `47.7 ms`, `tau = -8.725`) and `70.4%` (`qwen3emb`, `48.6 ms`, `tau = -8.375`). In Phase 17D, exact **`Z3` strictly outperforms 2-ary VSA** on both Gold (`72.9% vs 68.0%`, `6.1 ms`) and QLoRA (`62.1% vs 58.6%`, `5.2 ms`).

## Historical Research Ledger (Phases 1-17)

Every value below matches its cited JSON log verbatim:

| Phase | Milestone | Verified Result (Exact JSON) | Log |
|---:|---|---|---|
| **1** | Bare `EBT_v1` vs `AR` vs `Bi-JEPA` (6x6 world) | `EBT_M16` exact_valid: `29.7% / 10.9% / 4.7% / 3.5%` (`T1/T2/T3/T4`); `Bi-JEPA`: `46.5% / 3.1% / 1.2% / 3.1%`; `AR`: `73.4% / 43.8% / 48.4% / 21.5%` | [`phase1`](results/phase1_ebt_jepa_results.json) |
| **2 & 2.5** | IRED annealing + fairness audit vs `AR BoN-32` | P2 `IRED-EBT (K=40,M=32)`: `87.9% / 82.8% / 72.7% / 66.0%`; P2.5 `IRED-EBT`: `91.4% / 85.9% / 78.9% / 66.0%`; `Bi+IRED (K=24,M=4)` `T2=70.3% (1.18 ms)` vs `AR BoN-32+IRED` `T2=56.2%` (`T3: 41.4% vs 47.7%`) | [`phase2`](results/phase2_ired_ebt_results.json) / [`phase25`](results/phase25_fairness_audit.json) |
| **3** | Continuous Hopfield on unseen random graphs | `1-Hop (M=32)`: `U1=96.2% (4.16 ms)`, `U2=67.5% (3.16 ms)`, `U3=78.8% (3.68 ms)`, `U4_RU=73.8% (4.23 ms)`; `K=60` scaling `U4=75.6% (10.86 ms)`; `1+2+3-Hop (M=32)`: `U1=96.9%`, `U2=68.8%`, `U3=75.6%`, `U4=71.2%` | [`phase3`](results/phase3_hopfield_ebm_results.json) |
| **4.5** | Non-linear Horn-DAGs + unknown depth | `Test_EN (n=320)`: `overall_exact_pct=96.9%`, `auroc=0.9739`, `refuse_unprov_pct=100.0%`; `Test_RU->EN`: `80.9%` (`auroc=0.879`) | [`phase45`](results/phase45_auto_depth_unprovable.json) |
| **5** | Dual-channel `z_sem + z_sym` role-binding | `Dual_sem_sym` Role-Swap: `100.0%` (`ID_RU`, `EN_RU`, `OOD`); `decoder_exact_pct=100.0%`; E2E OOD Horn-DAG: `z_sem_only=47.1% (0.6813)`, **`z_sym_only=85.4% (0.8924)`**, `Dual=83.8% (0.8934)` | [`phase5`](results/phase5_text_role_binding_results.json) |
| **6.5** | Episodic Hopfield cleanup before FHRR | `0_Raw_Dual`: `61.3% (0.7091)`; **`1_Cleanup_ArgsPol_Only`**: **`75.0% (0.8151)`** (`+13.7 pp`); `2_Cleanup_Full4Slot->Dual`: `74.6% (0.8153)`; `3_Cleanup_Full4Slot->z_sym_open`: `74.2% (0.8185)` | [`phase65`](results/phase65_cleanup_fhrr_results.json) |
| **7** | Real `ProofWriter` OWA pilot (`val=45, test=116`) | `cos(Q, NOT Q): +0.8608 -> -0.0404`; `Cleanup+FHRR`: `77.6%` vs `1.5B Direct 61.2%` & `CoT 50.9%` (`RawQwen3=48.3%`, `Symbolic=79.3%`) | [`phase7`](results/phase7_real_proofwriter_results.json) |
| **8A** | `ProofWriter-510` fair audit (`1.5B` & `3B`) | Via Negativa `Cosine-FC` (`3.25-3.45 ms`, `33-36x` faster than GD): `1.5B=67.8%` (`>Sym 66.5%, p=0.0156`), `3B=73.3%` (`+22.3 pp` vs CoT `51.0%`) | [`phase8a`](results/phase8a_fair_audit_results.json) |
| **8B** | Human `FOLIO-203` unary pilot | Exposed non-Horn/binary boundary: `3b_ebt_jepa=36.0%` vs `3b_direct=53.7%` & `3b_cot=49.8%` | [`phase8b`](results/phase8b_folio_human_results.json) |
| **9** | Disjunctive/Reductio VSA + `NatLang-136` | `FOLIO` `36.0% -> 42.4%` (`88.2%` binary, `Gold unary=75.0%`); `NatLang` Asym-Cleanup `38.2% -> 44.1%` (`8:0, p=0.0078`) | [`phase9`](results/phase9_disjunctive_boundary_results.json) |
| **10** | 2-ary FHRR + `(English->FOL)` QLoRA `3B` | `58.6%` (`Unk=95.7%`, `53.5 tok`) vs `CoT 62.1%` (`59.4 tok`, `p=0.5825`); Gold VSA `71.9%` (superseded on clean FOL by `Z3` in 17D) | [`phase10`](results/phase10_relational_folio_results.json) |
| **11** | Brick 1 `16.08M` `ByteSpanVSAEncoder` | `ZeroShot=76.9%` (`Birds=100%`, `Swap=100%`); `MultiStyle=82.4%` (`NatLang=60.3%`, `Birds=63.3%`, `Swap=100%`, `0 tok`, `20 ms`) | [`phase11`](results/phase11_brick1_zero_llm_results.json) |
| **12** | Brick V `EditableVSAMemory` (`100 -> 50K`) | Historical `91.7%` vs `ExactSym 83.3%`; `100%` @ `50K` (`7.69 ms`, `99.1 MB`); PW-10K `99.0%` (pseudo-rep fixed & Porter audited in 17C) | [`phase12`](results/phase12_brick_v_editable_vsa_memory_results.json) |
| **13** | Brick B `0.34M` GNN + IRED-EBM CSP | Historical `100.0%` OOD (`58.38`, `40.9 ms`), NL `45/45` vs `3B 0%` (asymmetries & `einsum` fixed in 17A) | [`phase13`](results/phase13_brick_b_neural_ired_csp_results.json) |
| **14** | Unified 0%-LLM Core (`16.42M`: 1+V+B) | `100.0%` Policy/E2E (`17.12`, `194.2 ms`); 10K OOD `N=24: 524.5 ms`, `N=32: 691.8 ms` (`590.5 ms` deduct / `17.4 ms` EBM) | [`phase14`](results/phase14_unified_zero_llm_core_results.json) |
| **15** | Brick 1 v2 `16.69M` `RelationalFOLSpanEncoder` | `RelFOL-OOD-180=100.0%` (`40.2 ms`) vs `3B 72.2%`; `FOLIO-203=35.0% / 36.5%` (syntactic collapse in 17B) | [`phase15`](results/phase15_brick1_v2_relational_fol_results.json) |
| **16A/B** | Whole-Story Coref + Dual S2->S1 (`~338M`) | 16A `FOLIO=40.9%` vs `36.0%` (`p=0.0639`), `RelFOL=86.1%` (`Unk=61.7%`); 16B Macro `79.3%` (`Pooled 76.1%`, `57.3 ms`) | [`phase16`](results/phase16_whole_story_non_ar_folio_results.json) / [`phase16b`](results/phase16b_dual_process_results.json) |
| **17** | Independent Expert Audit (`A-E`, RTX 5060) | 17A **Brick B `99.5% / 58.36 / 16.8 ms`** beats CP-SAT 250ms & HiGHS 250ms; 17B `Para=33.3% (-66.7 pp)`; 17C `9.85 MB` @ 10K, `Porter 25/25 > ByteJL 14/25`; 17D `Z3 72.9% > VSA 68.0%`; 17E single-pass hooks `True`, Dual hurts vs best single on 3 held-out/OOD tests | [`phase17`](results/phase17_expert_audit_results.json) |
| **18** | Brick B v2 (`cap`+`D_rack`, vec polish, hybrid CP-SAT, GAP, QAPLIB) | P17A **`56.55 / 35.2 ms`** vs `8w CP-SAT 250ms 57.16`; `K=8` & `N=96` **`30:0`** vs `8w CP-SAT`; Hybrid **`7/8` wins** (`30:0` on `N=96`); GAP `60/60`: `0.258%` @ `39 ms` (`8w 250ms 0.014%`); QAPLIB `9/9`: **`2.75%`** vs `FAQ 8.72%` / `2opt 5.93%` | [`phase18`](results/phase18_brick_b_v2_results.json) |

## Quickstart & CLI

Core installation requires only `torch>=2.2` (zero `numpy` dependency). Optional extras: `qwen` (`transformers`, `accelerate`, `datasets`), `audit` (`ortools`, `scipy`, `z3-solver`, `nltk`), `dev` (`pytest`).

```bash
# Editable install (exposes the `ebt-jepa` console script)
pip install --no-deps --no-build-isolation -e .

# 1. Zero-weight Horn-DAG demo (True, False, Unknown; works on Windows without `-X utf8`)
ebt-jepa --demo --device cpu
python solve.py --demo --json --device cpu

# 2. Zero-weight relational FOL demo (quantifier soundness + Cyrillic entity preservation)
python solve.py --fol-demo --json --device cpu

# 3. Zero-weight seeded Weighted CSP demo (N=8, K=4, verified by evaluate_discrete_assignment)
python solve.py --csp-demo --seed 42 --json --device cpu

# 4. Phase 14 Unified Core demo (fails cleanly with exit code 2 if checkpoints are missing)
python solve.py --unified-demo --device cpu
python solve.py --unified-demo --allow-random-weights --device cpu

# 5. Legacy Riemannian Hopfield-IRED GD backend comparison
python solve.py --demo --backend hopfield_gd --device cpu

# 6. Free-form English via optional `qwen` extra
python solve.py --use-qwen \
  --theory "The circuit has the switch. The switch is on. If the circuit has the switch and the switch is on then the circuit is complete." \
  --question "The circuit is not complete."

# 7. Deterministic CPU test suite (28 tests)
pytest -v
```

## Repository Layout (`v1.0.0`)

- [`pyproject.toml`](pyproject.toml): `ebt-jepa` `v1.0.0` metadata (`torch>=2.2` core, extras `qwen` / `audit` / `dev`, `ebt-jepa` console script, `pythonpath = ["."]`).
- [`ebt_jepa/`](ebt_jepa/): zero-`numpy` core package (`cli.py`, `fhrr.py`, `hopfield_dag.py`, `grounding.py`, `relational_fol.py`, `slot_encoder.py`, `relational_slot_encoder.py`, `whole_story_fol_encoder.py`, `dual_process.py`, `vsa_memory.py`, `ebm_csp.py`, `unified_core.py`, `pipeline.py`, `__init__.py`).
- [`solve.py`](solve.py): thin 6-line wrapper delegating to `ebt_jepa.cli:main` (UTF-8 `stdout`/`stderr` configured automatically on Windows).
- [`tests/test_ebt_jepa_core.py`](tests/test_ebt_jepa_core.py): `28` deterministic CPU tests covering Byte-JL, unary/2-ary FHRR orthogonality, parameterized Skolemization, `!=`/Cyrillic/EOF parser soundness, Consistency Guard ordering and clean traces, double-negation/`cannot`/dup-premise grounding, lean RAM `EditableVSAMemory` + rule retraction without replacement + `compact()`, seeded `NeuralEnergyCSPPlanner` / `NeuralEnergyCSPPlannerV2` (2D weights, scale invariance, equivariance, vectorized 1-opt/2-swap polish exactness, lazy `ortools` CP-SAT `add_hint` hybrid), single-pass `DualProcessVSACore` forward-hook verification, `System1NLIClassifier` / `System1LatentEnergy` alias, `UnifiedCognitiveCore`, and CLI demos.
- [`.github/workflows/ci.yml`](.github/workflows/ci.yml): CPU CI running bare `pytest -v`, `ebt-jepa --demo --json --device cpu`, and `python solve.py --demo --json --device cpu`.
- [`experiments/`](experiments/): immutable Phase 1-16 scripts plus [`phase17_expert_audit_suite.py`](experiments/phase17_expert_audit_suite.py).
- [`results/`](results/): verified JSON logs (`*.pt` checkpoints and LLM caches are gitignored).
