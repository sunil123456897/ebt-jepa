# EBT-JEPA -> Soft VSA / Bochner-FHRR Neuro-Symbolic Reasoning

Fast, zero-weight-core neuro-symbolic Horn-DAG reasoning over continuous Vector-Symbolic Algebra (VSA) spaces (`0` learned graph parameters, `0` gradient steps in the default solver, `<3.5 ms/task` System-2 with full traced DAG proofs and honest open-world `Unknown` refusal).

> **Naming & Via Negativa Note:** The repository keeps its historical name `ebt-jepa` from Phases 1–6 (where synthetic-world JEPA encoders and Riemannian Hopfield-IRED gradient descent were developed). In the production `ebt_jepa/` package (Phases 7–8A), **no JEPA encoder or trained graph weights are used**, and a strict Via Negativa ablation on `ProofWriter-510` proved that replacing the 113 ms/task Riemannian Hopfield-IRED GD loop with pure **Soft VSA Cosine Forward-Chaining (`cosine_fc`)** over **Episodic Hopfield Cleanup + Bochner/FHRR phase-binding** is **`33–36x` faster (`3.3–3.5 ms/task`) AND `+0.7–0.8 pp` more accurate** (`1.5B: 67.8% vs 67.1%`, `3B: 73.3% vs 72.5%`). The legacy Riemannian GD planner remains available via `backend="hopfield_gd"` for ablations.

## Core Architecture

```text
Free-form Text (System-1)        Continuous VSA Geometry             Soft VSA System-2 (<3.5 ms/task)
-------------------------        -----------------------             --------------------------------
1-sentence local parser     -->  Slot Embeddings (Byte-JL or    -->  Cosine Forward-Chaining (S^{D-1})
(Qwen2.5-1.5B / 3B or            Qwen3-Embedding-0.6B)               - Soft cosine unification (cos >= 0.88)
 canonical FACT/RULE)                  |                             - Full topological DAG proof trace
                                 1-Step Episodic Hopfield Cleanup    - Forbidden-state barriers
                                 (mean-shift snap on episode vocab)  - Atomic Q AND implicative (P => Q)
                                       |                             - Calibrated OWA True / False / Unknown
                                 Bochner / FHRR Phase-Binding        (Optional: backend="hopfield_gd" legacy)
                                 cos(Q, NOT Q): +0.861 -> -0.040
                                 cos(Role-Swap): +0.56  -> ~0.00
```

## Phase 8A Fair Audit: `ProofWriter-510` (`test n = 510`, Symmetric 4-Shot Baselines & Honest Costs)

Strictly balanced real `tasksource/proofwriter` test set: **`170 True / 170 False / 170 Unknown`** across `228` unique theories (`2.24` questions/theory, `0` theory overlap with `val = 60`), **`102` per depth `D0 / D1 / D2 / D3 / D5`**, spanning `Standard (n=276: 62T/62F/152U)`, `BirdsElec_OOD (n=98: 49T/49F/0U)`, and `NatLang_Prose (n=136: 59T/59F/18U)`.

All numbers below come directly from [`results/phase8a_fair_audit_results.json`](results/phase8a_fair_audit_results.json) produced by [`experiments/phase8a_fair_audit.py`](experiments/phase8a_fair_audit.py). Threshold `tau` is calibrated strictly on `val (n=60)` via max-margin midpoint of the Neyman-Pearson plateau (`val Unknown recall >= 90%`).

| System (`test n = 510`) | Overall | `True / False / Unknown` | `D0 / D1 / D2 / D3 / D5` | `Standard` | `BirdsElec_OOD` | `NatLang` | `ms/task` | `tok/task` |
|---|---:|---|---|---:|---:|---:|---:|---:|
| `Qwen2.5-1.5B Direct (0-shot)` | 54.9% | `66.5 / 96.5 / 1.8%` | `59.8 / 64.7 / 54.9 / 54.9 / 40.2` | 34.1% | 98.0% | 66.2% | 26 | 2.0 |
| `Qwen2.5-1.5B CoT (0-shot)` | 49.0% | `45.3 / 10.0 / 91.8%` | `53.9 / 62.7 / 43.1 / 47.1 / 38.2` | 60.5% | 39.8% | 32.4% | 62 | 7.6 |
| `Qwen2.5-1.5B Direct (4-shot)` | 48.0% | `70.0 / 72.9 / 1.2%` | `54.9 / 50.0 / 50.0 / 46.1 / 39.2` | 32.6% | 80.6% | 55.9% | 41 | 2.0 |
| `Qwen2.5-1.5B CoT (4-shot)` | 48.4% | `67.6 / 55.9 / 21.8%` | `59.8 / 51.0 / 45.1 / 46.1 / 40.2` | 35.9% | 82.7% | 49.3% | 202 | 30.5 |
| **`Qwen2.5-1.5B + Soft VSA Cosine-FC (Ours, 0 GD)`** | **67.8%** | **`51.8 / 52.4 / 99.4%`** | **`95.1 / 91.2 / 49.0 / 43.1 / 60.8`** | **87.7%** | **87.8%** | 13.2% | 670 *(Sys2: 3.3)* | 107.3 *(234.3 unam.)* |
| `Qwen2.5-1.5B + Hopfield-IRED GD (Legacy Ablation)` | 67.1% | `50.0 / 51.2 / 100.0%` | `95.1 / 91.2 / 50.0 / 43.1 / 55.9` | 86.2% | 87.8% | 13.2% | 784 *(Sys2: 116.9)* | 107.3 *(234.3 unam.)* |
| `Qwen2.5-1.5B [Ceiling] Symbolic` | 66.5% | `51.8 / 48.2 / 99.4%` | `95.1 / 91.2 / 43.1 / 43.1 / 59.8` | 87.3% | 81.6% | 13.2% | 667 | 107.3 *(234.3 unam.)* |
| `Qwen2.5-3B Direct (0-shot, NF4)` | 38.6% | `32.9 / 22.4 / 60.6%` | `59.8 / 52.0 / 22.5 / 24.5 / 34.3` | 44.6% | 52.0% | 16.9% | 50 | 2.0 |
| `Qwen2.5-3B CoT (0-shot, NF4)` | 46.1% | `40.0 / 20.0 / 78.2%` | `52.9 / 50.0 / 45.1 / 44.1 / 38.2` | 54.0% | 41.8% | 33.1% | 698 | 184.6 |
| `Qwen2.5-3B Direct (4-shot, NF4)` | 35.9% | `54.7 / 17.6 / 35.3%` | `64.7 / 48.0 / 21.6 / 13.7 / 31.4` | 39.9% | 60.2% | 10.3% | 80 | 2.0 |
| `Qwen2.5-3B CoT (4-shot, NF4)` | 51.0% | `78.2 / 47.6 / 27.1%` | `64.7 / 48.0 / 46.1 / 41.2 / 54.9` | 47.1% | 63.3% | **50.0%** | 475 | 50.0 |
| **`Qwen2.5-3B + Soft VSA Cosine-FC (Ours, 0 GD)`** | **73.3%** | **`61.2 / 61.2 / 97.6%`** | **`99.0 / 100 / 51.0 / 44.1 / 72.5`** | **92.4%** | **100.0%** | 15.4% | 1469 *(Sys2: 3.5)* | 108.9 *(240.5 unam.)* |
| `Qwen2.5-3B + Hopfield-IRED GD (Legacy Ablation)` | 72.5% | `59.4 / 60.6 / 97.6%` | `98.0 / 100 / 52.0 / 44.1 / 68.6` | 90.6% | 100.0% | 16.2% | 1579 *(Sys2: 113.4)* | 108.9 *(240.5 unam.)* |
| `Qwen2.5-3B [Ceiling] Symbolic` | 72.9% | `60.6 / 60.6 / 97.6%` | `99.0 / 100 / 51.0 / 44.1 / 70.6` | 91.7% | 100.0% | 15.4% | 1465 | 108.9 *(240.5 unam.)* |

#### Exact Statistical & Cost Notes (Zero Hidden Shortcuts)
1. **McNemar exact significance tests (`test n = 510`):**
   - `1.5B Cosine-FC (67.8%)` vs `1.5B 4-shot CoT (48.4%)`: **189 wins vs 90 losses (`p < 1e-6`)**.
   - `1.5B Cosine-FC (67.8%)` vs `1.5B Symbolic Ceiling (66.5%)`: **7 wins vs 0 losses (`p = 0.0156`)** — statistically significant gain driven by soft unification of morphological/wording drift (`run through the circuit` vs `runs through the circuit` on `BirdsElec_OOD`: `87.8%` vs `81.6%`).
   - `3B Cosine-FC (73.3%)` vs `3B 4-shot CoT (51.0%)`: **188 wins vs 74 losses (`p < 1e-6`)**.
   - `3B Cosine-FC (73.3%)` vs `3B Symbolic Ceiling (72.9%)`: **2 wins vs 0 losses (`p = 0.50`)** — matches the exact symbolic ceiling at `3.45 ms/task` with `97.2%` traced multi-step DAG proofs on `D1+`.
2. **Honest per-theory token & latency accounting (no cross-theory dataset deduplication):**
   - Earlier logs reported `66.8–68.2 tok/task` by deduplicating sentences across *different* test theories. The table above fixes that: `107.3–108.9 tok/task` caches sentences **strictly within the same theory** (`2.24` questions/theory), and `234.3–240.5 tok/task` (`1,352–2,967 ms/task`) is the unamortized single-question cost.
   - Trade-off: 1-sentence LLM parsing currently uses `~2.2x` more tokens than `3B 4-shot CoT` (`108.9` vs `50.0 tok/task`), buying **`+22.3 pp` overall accuracy (`73.3%` vs `51.0%`)** and reliable OWA refusal (`97.6%` vs `27.1%` on `Unknown`). System-2 itself costs **`3.3–3.5 ms/task` and `0` LLM tokens**.
3. **Where 1-sentence parsing breaks (`NatLang = 13.2–15.4%`):**
   - `NatLang` contains `59T / 59F / 18U` (constant `Unknown` = `13.2%`), while `3B 4-shot CoT` reaches `50.0%`. Cache inspection shows three concrete System-1 causes: cross-sentence coreference loss (`Gary ... He's a nice guy` -> `he`), polarity errors on concessive clauses (`even when he is blue and cold`), and wide lexical drift (`is feeling cold` / `looks round`) outside the `beta = 24` local cleanup radius.

## Phase 8B: Human-Written `FOLIO` (`test n = 203`, Official Validation Split)

Balanced human-authored First-Order Logic stories (`72 True / 62 False / 69 Unknown`, `val = 60` from train with `0` story overlap, unary contrapositives enabled; [`results/phase8b_folio_human_results.json`](results/phase8b_folio_human_results.json)):

| System (`FOLIO test n = 203`) | Overall | `True / False / Unknown` | `ms/task` | `tok/task` |
|---|---:|---|---:|---:|
| `Qwen2.5-1.5B Direct` | 44.3% | `47.2 / 90.3 / 0.0%` | 26 | 2.0 |
| `Qwen2.5-1.5B CoT` | 45.8% | `40.3 / 14.5 / 79.7%` | 320 | 52.8 |
| `Qwen2.5-1.5B + EBT-JEPA (Legacy 1-sent)` | 34.0% | `2.8 / 1.6 / 95.7%` | 400 *(Sys2: 74)* | 66.8 *(152 unam.)* |
| `Qwen2.5-1.5B [Ceiling] Symbolic` | 34.0% | `2.8 / 0.0 / 97.1%` | 320 | 66.8 |
| **`Qwen2.5-3B Direct`** | **53.7%** | **`54.2 / 46.8 / 59.4%`** | **45** | **2.0** |
| `Qwen2.5-3B CoT` | 49.8% | `56.9 / 22.6 / 66.7%` | 809 | 176.8 |
| `Qwen2.5-3B + EBT-JEPA (Legacy 1-sent)` | 36.0% | `4.2 / 4.8 / 97.1%` | 922 *(Sys2: 74)* | 75.2 *(175 unam.)* |
| `Qwen2.5-3B [Ceiling] Symbolic` | 35.5% | `2.8 / 1.6 / 100.0%` | 841 | 75.2 |

#### Diagnosed `FOLIO` Bottlenecks (Target for Phase 9)
1. **37.9% of queries (`77/203`, including `76` implicative `If P then Q` conclusions)** were previously dropped to `("unknown", ...)` because `build_folio_episodes` only read `FACT` lines. Implicative `P => Q` queries are now natively supported in `ebt_jepa/grounding.py` and `ebt_jepa/pipeline.py` (Deduction Theorem for `True`, sound `T |- P ^ NOT Q` check for `False`).
2. **Isolated 1-sentence parsing** invents inconsistent free-form predicates and loses universal quantifiers (`Person_in_club` / `TeamX` instead of `X`), disconnecting `96%` of graphs even for the symbolic oracle.
3. **Non-Horn logic:** `FOLIO` requires disjunctive (`A v B` / `XOR`) case-splitting and `reductio ad absurdum` (with `val`-calibrated contradiction thresholds).

## Historical Research Ledger (Phases 1–7)

All historical experiments remain immutable in [`experiments/`](experiments/) with verified JSON logs in [`results/`](results/):

| Phase | Milestone / Question | Key Verified Result | Script / Log |
|---:|---|---|---|
| **1** | Bare `EBT_v1` vs `AR` vs `Bi-JEPA` on 6x6 world | Exposed spherical local minima (`29.7% / 10.9% / 4.7%`), still beat `Bi-JEPA` on hard forks & OOD | [`run_exp.py`](experiments/run_exp.py) / [`phase1`](results/phase1_ebt_jepa_results.json) |
| **2 & 2.5** | IRED annealing + Fairness Audit vs `AR BoN-32` | `IRED-EBT (413K)`: `91.4% / 85.9% / 78.9% / 66.0%`; `Bi+IRED (M=4, 1.18 ms)` beat `AR BoN-32 + IRED Scorer` | [`phase2_ired_ebt.py`](experiments/phase2_ired_ebt.py) / [`phase25`](results/phase25_fairness_audit.json) |
| **3** | Continuous Hopfield on unseen random graphs | Pure 1-Hop (`0` graph params, `3.7 ms`) beat 1+2+3-Hop: `U1=96.2%`, `U3_Forb=78.8%`, `RU->EN=75.6%` | [`phase3_hopfield_ebm.py`](experiments/phase3_hopfield_ebm.py) / [`phase3`](results/phase3_hopfield_ebm_results.json) |
| **4 & 4.5** | Non-linear Horn-DAGs (`A ^ B -> C`) + unknown depth `S` | `PairBridge` (`+18..19.5 pp`) + masked `logsumexp`: **`Test_EN OverallExact=96.9%`** (`AUROC=0.9739`, `UnprovRefuse=100%`) | [`phase45_auto_depth_and_unprovable.py`](experiments/phase45_auto_depth_and_unprovable.py) / [`phase45`](results/phase45_auto_depth_unprovable.json) |
| **5** | Dual-Channel `z_sem + z_sym (HRR + FHRR)` on OOD text | `100.0%` Role-Swap (`ID`, `EN<->RU`, `OOD`), `100%` (`36/36`) unbinding, E2E OOD Horn-DAG `85.4%` (`z_sem_only=47.1%`) | [`phase5_text_role_binding.py`](experiments/phase5_text_role_binding.py) / [`phase5`](results/phase5_text_role_binding_results.json) |
| **6 & 6.5** | Messy text (synonyms, negation, coref) + VSA Cleanup | 1-step Episodic Hopfield Cleanup before FHRR lifted E2E `61.3% -> 75.0%` (`+13.7 pp`, `AUROC 0.709 -> 0.819`, `0` params) | [`phase65_cleanup_fhrr.py`](experiments/phase65_cleanup_fhrr.py) / [`phase65`](results/phase65_cleanup_fhrr_results.json) |
| **7** | Real `tasksource/proofwriter` OWA pilot (`val=45, test=116`) | `Raw Qwen3-Emb cos(Q, NOT Q) = +0.861 -> Cleanup+FHRR = -0.040`; **`77.6%`** vs `1.5B Direct (61.2%)` & `CoT (50.9%)` | [`phase7_real_proofwriter.py`](experiments/phase7_real_proofwriter.py) / [`phase7`](results/phase7_real_proofwriter_results.json) |
| **8A** | Scaled `ProofWriter-510` + Fair Audit (`1.5B` & `3B`) | Via Negativa replaced GD with `Cosine-FC`: **`3B = 73.3%`** (`+22.3 pp` vs 4-shot CoT, `3.5 ms` Sys2), **`1.5B = 67.8% > Symbolic 66.5%` (`p=0.0156`)** | [`phase8a_fair_audit.py`](experiments/phase8a_fair_audit.py) / [`phase8a_fair_audit`](results/phase8a_fair_audit_results.json) |
| **8B** | Human-written `FOLIO` (`val=60, test=203`) | Exposed isolated 1-sentence parse & non-Horn boundary (`36.0%` vs `3B Direct 53.7%`) -> motivates Phase 9 | [`phase8b_folio_human.py`](experiments/phase8b_folio_human.py) / [`phase8b`](results/phase8b_folio_human_results.json) |

## Quickstart

```bash
# 1. Instant zero-weight CLI demo (True, False, Unknown — runs in <0.2s on CPU with traced proofs)
python -X utf8 -u solve.py --demo

# 2. Compare against the legacy Riemannian Hopfield-IRED GD backend
python -X utf8 -u solve.py --demo --backend hopfield_gd

# 3. Implicative query (P => Q) via Deduction Theorem & sound refutation
python -X utf8 -u solve.py \
  --theory "RULE: X | is a student | + => X | attends events | +
RULE: X | attends events | + => X | is engaged | +" \
  --question "RULE: Bonnie | is a student | + => Bonnie | is engaged | +"

# 4. Solve free-form English theory with local Qwen2.5-1.5B + Qwen3-Embedding-0.6B + Soft VSA System-2
python -X utf8 -u solve.py --use-qwen \
  --theory "The circuit has the switch. The switch is on. If the circuit has the switch and the switch is on then the circuit is complete." \
  --question "The circuit is not complete."

# 5. Run deterministic unit & integration test suite (CPU)
python -m pytest tests/ -v
```

## Repository Layout

- [`ebt_jepa/`](ebt_jepa/): core library (`fhrr.py`, `hopfield_dag.py` with default `solve_single_goal_cosine_fc` + legacy `HopfieldHornDAGPlanner`, `grounding.py` with `P => Q` query support, `pipeline.py`).
- [`solve.py`](solve.py): standalone CLI (`--backend cosine_fc | hopfield_gd`, canonical or `--use-qwen` free-form English).
- [`tests/`](tests/): deterministic CPU `pytest` suite (`8` tests covering Byte-JL invariance, FHRR negation/role-swap orthogonality, Cleanup, masked Horn padding, 5-hop DAG traced proofs, `P => Q` soundness, and CLI smoke).
- [`experiments/`](experiments/): immutable Phase 1–8B reproduction scripts and [`phase8a_fair_audit.py`](experiments/phase8a_fair_audit.py).
- [`results/`](results/): verified JSON benchmark logs (`*.pt` checkpoints and large LLM caches are gitignored).
