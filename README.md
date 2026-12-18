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

## Phase 16 — Dual-Process 0%-AR-LLM Cognitive Core: Whole-Story Coreference VSA (`System 2`) + Non-AR Latent Energy (`System 1`, `0` tokens)

Phase 16 closes the final open frontier of the repository — **human-written Wikipedia `FOLIO-203` WITHOUT any autoregressive LLM (`0` generated tokens)** — in two honest, verified stages:

1. **Phase 16A — Whole-Story Cross-Sentence Coreference FOL Encoder ([`ebt_jepa/whole_story_fol_encoder.py`](ebt_jepa/whole_story_fol_encoder.py), [`experiments/phase16_whole_story_non_ar_folio.py`](experiments/phase16_whole_story_non_ar_folio.py)):**
   - Encodes an entire reasoning story (`Premises + Conclusion`) in a single bidirectional `answerdotai/ModernBERT-base` pass (`155.9M` params, `0` tokens), decodes Schema v2 slots (`K = 8`, arity `1..3`, nested `LHS_SUB`/`RHS_SUB` -> `96.5%` FOLIO val coverage, `65.0%` val oracle), and unifies cross-sentence paraphrases & entity aliases via a symmetric pairwise coreference head + zero-weight `IntraWordByteJL` lexical anchors + average-linkage clustering into orthogonal canonical symbols (`max_off_cos = 0.498`).
   - **Verified Coreference Gain & Honest Boundary:** Cross-sentence coreference lifted `VAL-60` by **`+10.0 pp`** over raw spans even with frozen `Qwen3-Embedding-0.6B` (`46.7%` vs `36.7%`), lifted `FOLIO-203` to **`41.4%` / `40.9%`** vs `36.0%` raw-span ablation (`17:7`, `p = 0.064`) and `36.5%` Phase 15, and achieved **`100.0%` (`6/6`) firing precision on `VAL-60`** when self-gated by `ParseConf >= 0.92`. At the same time, two independent runs honestly exposed the structural ceiling of parallel fixed-slot serialization from `318` Wikipedia stories (`exact_n_slots = 59.3%`, `pF1 = 46.1%`), motivating epistemic escalation to a Non-AR System 1.
2. **Phase 16B — Unified 0%-AR-LLM Dual-Process Core ([`ebt_jepa/dual_process.py`](ebt_jepa/dual_process.py), [`experiments/phase16b_dual_process_vsa_system1.py`](experiments/phase16b_dual_process_vsa_system1.py)):**
   - Pairs our formal **System 2 VSA Suite** (`Brick 1 v2` `16.69M` + `Brick 1` `16.08M` + `WholeStoryFOLEncoder` `155.9M` -> `Bochner/FHRR` `DPLL-2` & `Cosine-FC`) with **System 1 (`System1LatentEnergy`, `ModernBERT-base` `149.6M`, `0` tokens, `14.6 ms/story`)** trained strictly on balanced `all-nli` (`90,000` pairs -> `88.2%` dev) + `FOLIO clean_train` (`929` rows / `318` stories with `25%` balanced short-proof `all-nli` replay; `0` overlap with `FOLIO val/test`, `0` exposure to `RelFOL-OOD` or `ProofWriter`).
   - **Dataset-Agnostic Epistemic Routing:** One single `DualProcessVSACore` runs across all three benchmarks using weakest-link `ParseConf` gates (`tau_rel_complete = 0.990`, `tau_horn_complete = 0.995`, `tau_ws_conf = 0.920`, calibrated strictly on validation splits).

All numbers below come directly from [`results/phase16b_dual_process_results.json`](results/phase16b_dual_process_results.json) (and [`results/phase16_whole_story_non_ar_folio_results.json`](results/phase16_whole_story_non_ar_folio_results.json)).

### Three-Row Honest Comparison Across All 3 Benchmarks (`893` Total Questions, `0%` AR-LLM, `0` Generated Tokens)

| System (`0` generated tokens for Phase 16B) | `FOLIO-203` *(Human)* | `RelFOL-OOD-180` *(Crypto OOD)* | `ProofWriter-510` *(Std/Nat/Birds)* | **3-Bench Macro** | **Pooled-893** | Avg `ms` | `tok` |
|---|---:|---:|---:|---:|---:|---:|---:|
| *(AR-LLM Reference)* `Qwen2.5-3B CoT (4-shot / 2-shot)` | 62.1% | 72.2% | 51.0% | 61.8% | — | `574–3,358` | `59–109` |
| *(AR-LLM Reference)* `Phase 10 QLoRA Qwen3B + 2-ary VSA` | 58.6% | — | — | — | — | 827.1 | 53.5 |
| **`System 1 Only` (`ModernBERT-base 149.6M` Latent Energy)** | **70.0%** *(T 68.1 / F 67.7 / U 73.9)* | 54.4% *(XOR 30%, ∃x 37%)* | 41.2% *(Nat 14.7%, Std 48.2%)* | 55.2% | 50.4% *(450/893)* | **14.6** | **0.0** |
| **`System 2 Only` (Formal Neuro-Symbolic VSA Suite)** | 38.4% *(val60=50.0%, S2 prec 100%)* | **100.0%** *(180/180)* | **75.1%** *(Std 89.5%, Birds 63.3%)* | 71.2% | 71.8% *(641/893)* | 52.3 | **0.0** |
| **`DUAL System 2 -> System 1` (`DualProcessVSACore`)** | **66.0%** *(val60=68.3%, +3.9pp vs 3B CoT)* | **100.0%** *(180/180, 24.9 ms)* | **71.8%** *(Std 82.2%, Nat 56.6%)* | **79.3%** | **76.1%** *(680/893)* | **57.3** | **0.0** |

> **Key Statistical & Honest Trade-off Takeaways:**
> - **Pooled across all `893` questions (`FOLIO-203` + `RelFOL-OOD-180` + `ProofWriter-510`), `Dual System 2 -> System 1` beats EVERY single component AND the 3B AR-LLM:** **`301:71` (`p = 8.10e-35`)** over System 1 Only (**`+24.1 pp` Macro**), **`74:35` (`p = 2.38e-4`)** over System 2 Only (**`+8.1 pp` Macro**), and **`+17.5 pp` Macro** over `Qwen2.5-3B CoT` (`79.3%` vs `61.8%`) with **`0` generated tokens** and `57.3 ms` average latency!
> - **Per-benchmark honesty:** Pure `System 1` (`14.6 ms`, `0` tok) achieved an extraordinary **`70.0%`** on human `FOLIO-203` (`+7.9 pp` over `3B 4-shot CoT`, `+11.4 pp` over Phase 10 QLoRA, perfectly balanced `T=68.1 / F=67.7 / U=73.9%`), slightly edging Dual (`66.0%`, `5:13, p = 0.096`) because System 2's fired precision on unseen test Wikipedia prose was `52.5%` (`21/40`, vs `100.0%` `10/10` on `val=60`). Conversely, pure `System 1` collapsed to `54.4%` on unseen crypto-vocab `RelFOL-OOD-180` (`Dual: 100.0%, 82:0, p < 1e-6`) and `41.2%` on multi-hop `ProofWriter-510` (`Dual: 71.8%, 214:58, p < 1e-6`, where System 2's formal `Standard` accuracy hit `89.5%` vs Dual `82.2%`, `4:21`, as `123` unproved items fell back to 0-shot System 1).

## Phase 15 — Brick 1 v2: Standalone 0%-LLM `16.69M` `RelationalFOLSpanEncoder` (`P(x, y)`, `∀ / ∃ / ∀x∀y / ∨ / ⊕ / ¬`, `0` tokens)

[`ebt_jepa/relational_slot_encoder.py`](ebt_jepa/relational_slot_encoder.py) upgrades Brick 1 from unary Horn clauses to full **2-ary Relational First-Order Logic** in a single parallel non-autoregressive pass (`16,693,405` params = `16.69M`, `0%` LLM, `0` BPE, `0` generated tokens, `100.0%` syntactically valid FOL output feeding `score_relational_fol_vsa`). Trained strictly from scratch (`706.6 MB` peak VRAM, `462.5s`) on `24,000` synthetic 2-ary FOL sentences (`65%` Lexical OOD) + `1,605` span-aligned clean `FOLIO train` pairs (`x5` with `45%` on-the-fly Lexical OOD span replacement; `0` story overlap with `val=60` and `test=203`).

All numbers below come directly from [`results/phase15_brick1_v2_relational_fol_results.json`](results/phase15_brick1_v2_relational_fol_results.json) produced by [`experiments/phase15_brick1_v2_relational_fol.py`](experiments/phase15_brick1_v2_relational_fol.py).

### Benchmark A — `RelFOL-OOD-180` (`60T / 60F / 60U`, 100% Unseen Crypto-Vocab, 2-ary + Quantifiers + XOR)

| System (`test n = 180`, 100% unseen `Xylar-42`, `krenic`, `drelal`) | Params / LLM? | Overall | `True / False / Unknown` | `RoleSwap` | `2-ary Chain` | `XOR` | `∃x` | `∀x∀y` | `No/None` | `ms/task` | `tok/task` | McNemar |
|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `Qwen2.5-3B-Instruct (2-shot CoT, NF4)` | 3,000M (Yes) | 72.2% | `86.7 / 53.3 / 76.7%` | 90.0% | 60.0% | 70.0% | 83.3% | 70.0% | 60.0% | 666.7 *(batched)* | 59.3 | — |
| **`Brick 1 v2 (0% LLM, ByteJL) + 2-ary VSA`** | **16.69M (0% LLM)** | **100.0%** | **`100 / 100 / 100%`** | **100.0%** | **100.0%** | **100.0%** | **100.0%** | **100.0%** | **100.0%** | **40.2** | **0.0** | **`50:0` (`p < 1e-6`)** |

### Benchmark B — Official Human-Written `FOLIO-203` (`test n = 203`, Honest Reality Check)

| System (`FOLIO-203`, `val=60` calibrated in `[-9.95, -7.50]`) | Parser Params | `LLM?` | Overall | `True / False / Unknown` | `parse_ok` | `ms/task` | `tok/task` |
|---|---:|---|---:|---|---:|---:|---:|
| `Phase 8B: 1-sent unary Qwen3B + Hopfield GD` | 3,000M | Yes | 36.0% | `4.2 / 4.8 / 97.1%` | — | 922.2 | 75.2 |
| **`Phase 15: Brick 1 v2 (ByteJL, 0 emb weights)`** | **16.69M** | **No (0%)** | **35.0%** | `4.2 / 1.6 / 97.1%` | **100.0%** | **48.4** | **0.0** |
| **`Phase 15: Brick 1 v2 (Qwen3-Emb-0.6B cleanup)`** | **16.69M** | **No LLM gen** | **36.5%** | `12.5 / 3.2 / 91.3%` | **100.0%** | **78.9** | **0.0** |
| `Phase 10: Whole-Story QLoRA Qwen3B + 2-ary VSA` | 3,000M | Yes | **58.6%** | `43.1 / 35.5 / 95.7%` | 100.0% | 827.1 | 53.5 |
| `[Upper Bound] Gold FOL + 2-ary VSA (ByteJL)` | 0M | No | **71.9%** | `59.7 / 56.5 / 98.6%` | 100.0% | 47.7 | 0.0 |

> **Honest Diagnosis of the Human `FOLIO-203` Frontier (`36.5%` vs `100.0%` on `RelFOL-OOD-180`):** On clean unseen `FOLIO` sentences (`All eels are fish`, `Everything displayed in the collection is either a plant or an animal`), `16.69M` `Brick 1 v2` produces exact Gold-matching 2-ary + XOR FOL (`∀x (Displayed_in(x, collection) → (Plant(x) ⊕ Animal(x)))`). However, isolated 1-sentence span extraction from `318` train stories cannot keep spans consistent across long Wikipedia paragraphs (`regularly drink coffee` splitting into `Regularly(x) ∧ Drink(x)` vs `Regularly_drink(x)` across sentences) or parse 3-level nested subordinate prose — clearly isolating the exact next requirement for open-domain human FOL: **whole-story cross-sentence entity/predicate alignment** (or a compact pretrained encoder backbone fine-tuned as a non-AR span pointer).

## Phase 14 — Unified 0%-LLM Cognitive Core (`16.42M` total: Bricks 1 + V + B, `0` tokens)

[`ebt_jepa/unified_core.py`](ebt_jepa/unified_core.py) stitches all three independently verified zero-LLM bricks into a single end-to-end cognitive agent (**`UnifiedCognitiveCore`**, `16,419,399` params = `16.08M` Brick 1 + `0` Brick V + `0.34M` Brick B, `0%` LLM, `0` BPE, `0` autoregressive token generation):

```text
Raw English Stream (facts, 2-hop policy rules, live belief revisions & rule retractions)
   │
   ▼  [Brick 1: 16.08M ByteSpanVSAEncoder — single parallel pass, 0 tokens]
Continuous Byte-JL + Bochner/FHRR Vectors on S^{D-1}
   │
   ▼  [Brick V: EditableVSAMemory — 10,000+ facts (19.6 MB), instant edits, 0.12 ms rollback]
Cone-Scoped Multi-Hop Soft VSA Policy Deduction (exact DAG proof traces)
   │
   ▼  [Brick B: 0.34M NeuralEnergyCSPPlanner — Self-Play Amortized GNN + RMS-Nesterov IRED]
Verified Global Schedule (0 hard conflicts, 0 capacity overflows, 0 policy violations)
```

All numbers below come directly from [`results/phase14_unified_zero_llm_core_results.json`](results/phase14_unified_zero_llm_core_results.json) produced by [`experiments/phase14_unified_zero_llm_core.py`](experiments/phase14_unified_zero_llm_core.py).

### Suite 1 — Head-to-Head vs `Qwen2.5-3B-Instruct (NF4)` & Component Necessity Ablations (`n = 40` T1/T2 checkpoints, `N_tasks in {8, 12}` + `40` distractors)

| System | Params / LLM? | `Policy Exact` *(F1)* | `E2E Feas` *(T1 / T2)* | `Feas Soft Cost` | `ms/cycle` | `tok` | McNemar vs Unified (`n=40`) |
|---|---|---:|---:|---:|---:|---:|---|
| `Qwen2.5-3B-Instruct (1-shot CoT)` | 3,000M (Yes) | 0.0% *(0.239)* | 0.0% *(0% / 0%)* | — | 5,886.2 | 82.0 | **`40:0` (`p < 1e-6`)** |
| `Ablation A: Bricks 1+V ONLY (No Brick B EBM)` | 16.08M (No) | 100.0% *(1.000)* | 0.0% *(0% / 0%)* | — | 177.3 | 0.0 | **`40:0` (`p < 1e-6`)** |
| `Ablation B: Brick B ONLY (No Bricks 1+V)` | 0.34M (No) | 0.0% *(0.000)* | 5.0% *(5% / 5%)* | 17.92 | 16.4 | 0.0 | **`38:0` (`p < 1e-6`)** |
| `Ablation C: Frozen Memory (No Live T2 Edits)` | 16.42M (No) | 50.0% *(0.786)* | 70.0% *(100% / 40%)* | 17.94 | 190.0 | 0.0 | **`12:0` (`p = 0.00049`)** |
| **`Unified 0%-LLM Core (Bricks 1 + V + B)`** | **16.42M (0% LLM)** | **100.0%** *(1.000)* | **100.0%** *(100% / 100%)* | **17.12** *(T1 17.28 -> T2 16.95)* | **194.2** | **0.0** | **`Rollback = 100.0%`** |

### Suite 2 — OOD Scale Stress Test (`OOD N_tasks = 24, 32` inside `10,000`-Fact Memory, `n = 40` checkpoints, `0%` LLM)

| Scale (`10,000` background facts in Brick V, `19.62 MB` RAM) | `Policy Exact` | `E2E Feas` *(T1 / T2)* | `Soft Cost` | `Total ms` *(Deduct + EBM)* | Live Text Edit / Rollback |
|---|---:|---:|---:|---:|---|
| **`OOD N_tasks = 24` (`n = 20` checks)** | **100.0%** | **100.0%** *(100% / 100%)* | **37.88** | `524.5 ms` *(506.9 + 17.3)* | `25.0 ms` edit / `0.12 ms` rollback |
| **`OOD N_tasks = 32` (`n = 20` checks)** | **100.0%** | **100.0%** *(100% / 100%)* | **50.01** | `691.8 ms` *(674.0 + 17.5)* | **`100.0%` exact rollback** |

## Phase 13 — Brick B: Self-Play Amortized GNN + RMS-Nesterov IRED-EBM on Weighted Global CSP (`ID N = 12` -> Zero-Shot `OOD N = 24, 32, 48`)

[`ebt_jepa/ebm_csp.py`](ebt_jepa/ebm_csp.py) introduces **`NeuralEnergyCSPPlanner`** (`335,809` params = **`0.34M`**, `51.9 MB` peak train VRAM, `0%` LLM, `0` human labels) for global combinatorial + continuous-constraint satisfaction (**Weighted Datacenter Resource-Scheduling CSP**: hard conflict edges `c_u != c_v` + hard forbidden slots + NP-hard continuous per-server bin-packing capacities `sum w_u <= cap_c` + quadratic rack-distance communication costs `A_comm[u,v] * |c_u - c_v| / (K - 1)`), where **BOTH** autoregressive LLMs (`AR / CoT`) **AND** deterministic Horn forward-chaining (`Cosine-FC`) are physically blind (`0.0%` feasible).

**Architecture & Via Negativa Finding:** Direct 24-step BPTT through low-temperature `softmax(z / 0.06)` suffered `1/tau` gradient explosion; replacing BPTT with **100% label-free Self-Play Expert Iteration** (distilling self-discovered Physics-IRED basins strictly on small graphs `N in {10, 12, 14}` into a 4-layer size-invariant, node-equivariant GNN in `25.1s`) + **Split-Portfolio RMS-Nesterov Free-Energy Annealing** (`M/2 = 32` GNN-warm-started + `M/2 = 32` random-exploration GPU replicas, **`0` discrete polish steps / pure continuous `argmax`**) transfers zero-shot up to **`3.4x` larger unseen graphs (`OOD N = 48`)** and connects directly to Brick V via `derive_forbidden_mask_from_memory`.

All numbers below come directly from [`results/phase13_brick_b_neural_ired_csp_results.json`](results/phase13_brick_b_neural_ired_csp_results.json) produced by [`experiments/phase13_brick_b_neural_ired_csp.py`](experiments/phase13_brick_b_neural_ired_csp.py).

### Main Benchmark — Zero-Shot OOD Size Transfer (`N = 24, 32, 48`, `n = 150` OOD / `n = 200` total)

| System (`raw continuous argmax`, `0` discrete polish) | Params | `OOD Feas (n=150)` | `OOD Soft Cost` *(ratio vs planted)* | `ID N=12` | `OOD N=24` | `OOD N=32` | `OOD N=48` | `OOD ms` | Paired Wins vs Brick B-45 (`OOD n=150`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `Cosine-FC (Horn Forward-Chaining)` | 0M | 0.0% | — | 0.0% | 0.0% | 0.0% | 0.0% | 0.1 | `150:0` (`p < 1e-6`) |
| `AR-CSP-Transformer Greedy` *(same 900 train)* | 0.51M | 0.0% | — | 0.0% | 0.0% | 0.0% | 0.0% | 77.3 | `150:0` (`p < 1e-6`) |
| `AR-CSP-Transformer BoN-32` *(same 900 train)* | 0.51M | 0.0% | — | 8.0% *(23.22)* | 0.0% | 0.0% | 0.0% | 97.5 | `150:0` (`p < 1e-6`) |
| `Classical Min-Conflicts (25 ms cap)` | 0M | 65.3% | 68.61 *(0.935)* | 98% *(24.62)* | 86% *(52.12)* | 74% *(70.40)* | 36% *(104.31)* | 28.8 | `150:0` (`p < 1e-6`) |
| `Classical SA — CPU Incremental (25 ms cap)` | 0M | 98.0% | 64.00 *(0.801)* | 100% *(23.49)* | 100% *(44.73)* | 98% *(58.93)* | 96% *(89.24)* | 25.5 | `143:6` (`p < 1e-6`) |
| `GPU-Parallel Discrete Gibbs SA (M=64, CUDA)` | 0M | 100.0% | 63.76 *(0.788)* | 100% *(22.60)* | 100% *(43.03)* | 100% *(57.43)* | 100% *(90.82)* | 124.7 | `137:11` (`p < 1e-6`) |
| `Classical DSATUR Branch-and-Bound (25 ms)` | 0M | 100.0% | 62.66 *(0.777)* | **100% *(22.07)*** | 100% *(42.64)* | 100% *(57.43)* | 100% *(87.92)* | 25.3 | `127:18` (`p < 1e-6`) |
| `Pure Physics RMS-IRED-12 (0 params, fast)` | 0M | 80.7% | 63.78 *(0.809)* | 100% *(22.62)* | 88% *(44.11)* | 82% *(60.03)* | 72% *(92.10)* | 10.8 | *(vs Brick B-12: `117:33`, `p<1e-6`)* |
| **`Brick B: Amortized GNN + IRED-12 (fast)`** | **0.34M** | **92.7%** | **61.89** *(0.776)* | 98% *(22.39)* | 94% *(43.40)* | 94% *(56.99)* | 90% *(86.33)* | **14.0** | `+12.0 pp` feas (`21:3`, `p=0.00028`) |
| `Pure Physics RMS-IRED-45 (0 params, deep)` | 0M | 98.7% | 58.53 *(0.733)* | 98% *(22.06)* | 100% *(41.14)* | 100% *(53.81)* | 96% *(81.54)* | 50.1 | **`87:58` (`p = 0.0197`)** |
| **`Brick B: Amortized GNN + IRED-45 (deep)`** | **0.34M** | **100.0%** | **58.38** *(0.729)* | **100% *(22.23)*** | **100% *(41.06)*** | **100% *(53.83)*** | **100% *(80.24)*** | **40.9** | — |

### Natural-Language CSP Subset vs `Qwen2.5-3B-Instruct (NF4)` (`n = 45`: `N = 8, 12, 16`)
- **`Qwen2.5-3B-Instruct` (1-shot CoT, `apply_chat_template`):** **`0.0%` feasible** (`0/45`; `avg_hv = 13.5 / 29.6 / 42.4`), `17,780 ms/task`, `160.0 tok/task`.
- **`Brick B: Amortized GNN + IRED-45` (`0.34M`, `0%` LLM):** **`100.0%` feasible (`45/45`)**, `soft = 20.90` (`0.762x` planted), **`40.8 ms/task`** (`436x` faster, `0` tokens, McNemar **`45:0`, `p < 1e-6`**).

> **Honest Note on Where Continuous EBM Wins vs Classical Solvers:** On small `N = 12` instances, exact `DSATUR` Branch-and-Bound finishes in `3.7 ms` (`soft = 22.07`), and on pure unweighted 4-coloring without continuous capacities, `DSATUR` MRV remains faster up to `N = 48`. Continuous Free-Energy IRED dominates when **NP-hard continuous bin-packing capacities + hard conflicts + quadratic coupling** interact at `N >= 24`, where discrete single-flip moves hit 2-swap overflow walls and Branch-and-Bound hits its exponential tree wall (`OOD N = 48`: **`80.24`** vs `DSATUR = 87.92`, `SA-CPU = 89.24`, `GPU-Gibbs-SA = 90.82`).

## Phase 12 — Brick V: Editable Scalable VSA Memory (`100 -> 50,000` Dynamic Facts, `0%` LLM, `<8–15 ms/query`)

[`ebt_jepa/vsa_memory.py`](ebt_jepa/vsa_memory.py) introduces **`EditableVSAMemory`**: a zero-retraining, dynamically editable Bochner/FHRR Vector-Symbolic episodic memory that pairs directly with Brick 1 (`ByteSpanVSAEncoder`) for end-to-end 0%-LLM text ingestion, instant belief revision (`upsert` / `delete` / `retract_rule` / exact `O(delta)` `rollback`), and cone-scoped multi-hop Soft VSA reasoning across `10,000–50,000+` active facts and `500+` Horn rules.

Rather than crushing 10,000 facts into a single noisy superposition vector (`SNR = sqrt(256/10000) = 0.16`) or running softmax Hopfield cleanup over 10,000 distractors (partition-function dilution), `EditableVSAMemory` performs vectorized **backward rule-cone + entity-frontier + existential-witness extraction** (`<0.5 ms` at 50K facts) followed by **gated local-cone Hopfield cleanup** (`max_cos >= 0.85`, preserving `100%` OWA `Unknown` refusal while unifying morphological drift) and localized `solve_single_goal_cosine_fc`.

All numbers below come directly from [`results/phase12_brick_v_editable_vsa_memory_results.json`](results/phase12_brick_v_editable_vsa_memory_results.json) produced by [`experiments/phase12_brick_v_editable_vsa_memory.py`](experiments/phase12_brick_v_editable_vsa_memory.py).

### Suite 1 — Head-to-Head vs `Qwen2.5-3B-Instruct (NF4)` & `Exact Symbolic Datalog` (`N = 50, 200, 10,000` facts)

Six balanced dynamic-memory categories (`n = 108` total queries across `N = 50, 200, 10,000`; `Qwen2.5-3B` evaluated with its native `apply_chat_template` 2-shot Instruct prompts):

| System | LLM? | Overall | `N=50` | `N=200` | `N=10,000` | `Base_3Hop` | `Belief_Rev` | `Alt_Support` | `Rule_Retract` | `Morph_Drift` | `OWA_Unk` | `ms/query` | `tok/q` | Paired McNemar vs Brick 1+V |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `Qwen2.5-3B Full-Ctx Direct (2-shot)` | Yes (3B) | 13.9% *(n=72)* | 13.9% | 13.9% | OOM/N/A | 0.0% | 50.0% | 0.0% | 0.0% | 0.0% | 33.3% | 1,056 | 2.0 | `56:0` (`p < 1e-6`) |
| `Qwen2.5-3B Full-Ctx CoT (2-shot)` | Yes (3B) | 29.2% *(n=72)* | 25.0% | 33.3% | OOM/N/A | 0.0% | 66.7% | 0.0% | 33.3% | 0.0% | 75.0% | 3,542 | 48.8 | `45:0` (`p < 1e-6`) |
| `Qwen2.5-3B RAG Full-KB Top-16 CoT` | Yes (3B) | 34.3% *(n=108)* | 27.8% | 38.9% | 36.1% | 5.6% | 100.0% | 0.0% | 38.9% | 0.0% | 61.1% | 2,415 | 44.4 | `62:0` (`p < 1e-6`) |
| `Qwen2.5-3B RAG Oracle-Rules Top-12 CoT` | Yes (3B) | 63.9% *(n=108)* | 63.9% | 61.1% | 66.7% | 50.0% | 77.8% | 50.0% | 66.7% | 44.4% | 94.4% | 2,727 | 50.1 | `33:3` (`p = 2.3e-7`) |
| `Exact Symbolic Datalog (exact string)` | No (0M) | 83.3% *(n=108)* | 83.3% | 83.3% | 83.3% | 100.0% | 100.0% | 100.0% | 100.0% | **0.0%** | 100.0% | 0.12 | 0.0 | `9:0` (`p = 0.0039`) |
| **`Brick 1 (16.1M) + Brick V (0% LLM)`** | **No (0%)** | **91.7%** *(n=108)* | **91.7%** | **91.7%** | **91.7%** | **100.0%** | **100.0%** | **100.0%** | **100.0%** | **50.0%** | **100.0%** | **13.3** | **0.0** | — |

### Suite 2 & Suite 3 — `100 -> 50,000` Scaling Curve & Real `ProofWriter` 10K-Haystack (`0%` LLM)

| Benchmark (`EditableVSAMemory` on RTX 5060) | Active Facts | Rules | Accuracy | Near-Twin / Rollback | Edit Latency | Query Latency | Extracted Cone | Memory (RAM) vs `Qwen3B` KV |
|---|---:|---:|---:|---|---:|---:|---:|---|
| Vector Scale `N = 100` (`Node-00000..`) | 101 | 500 | **100.0%** | `True / True (0.07 ms)` | `2.13 ms` | `8.12 ms` | `1.0f / 2.3r` | `1.2 MB` *(vs ~35 MB)* |
| Vector Scale `N = 1,000` | 1,001 | 500 | **100.0%** | `True / True (0.06 ms)` | `2.23 ms` | `7.58 ms` | `1.0f / 2.3r` | `3.0 MB` *(vs ~352 MB)* |
| Vector Scale `N = 10,000` | 10,001 | 500 | **100.0%** | `True / True (0.07 ms)` | `2.34 ms` | `7.51 ms` | `1.0f / 2.3r` | `20.6 MB` *(vs ~3,516 MB)* |
| **Vector Scale `N = 50,000`** | **50,001** | **500** | **100.0%** | **`True / True (0.06 ms)`** | **`2.24 ms`** | **`7.69 ms`** | **`1.0f / 2.3r`** | **`99.1 MB`** *(vs ~17,578 MB, **177x smaller**)* |
| **Raw English Text `10,009` sents (`Brick 1 -> Brick V`)** | **10,001** | **8** | **100.0%** | `522.7 sents/s` *(19.2s)* | **`6.89 ms`** | **`14.48 ms`** | `1.0f / 2.3r` | **`19.6 MB`** (`0` tokens) |
| **Real `ProofWriter` in `10,000`-Haystack (`n = 100`)** | **10,000+** | real | **99.0%** | `Std=98.5%, BirdsElec=100%` | `7/7` CF ok | **`17.75 ms`** | **`3.29 / 10,000`** | **`99.97%` distractor rejection** |

> **Honest Boundary on `Morph_Drift_Query` (`50.0%` vs `0.0%` Exact Symbolic):** Zero-weight `IntraWordByteJL` byte n-grams unify longer stem-preserving drifts (`is glowing bright` vs `is glow bright`: `cos = 0.918`; `is sparking wildly` vs `is spark wildly`: `cos = 0.916`), while shorter `-ing` drops (`humming loudly` vs `hum loudly`, `cos < 0.88`) abstain cleanly to `Unknown` rather than hallucinating.

## Phase 11 — Brick 1: Standalone 0%-LLM `ByteSpanVSAEncoder` (16.1M params, `0` tokens, `20 ms/task`)

To move beyond an external add-on over pretrained LLMs, [`ebt_jepa/slot_encoder.py`](ebt_jepa/slot_encoder.py) introduces **`ByteSpanVSAEncoder`** (`16.08M` parameters trained from scratch, `0` pretrained LLM weights, `0` BPE, `0` autoregressive token generation): an intra-word Byte-CNN + 6-layer Bidirectional Transformer + 2-layer parallel Slot-Pointer Decoder that maps raw sentences directly into continuous `IntraWordByteJL` + `Bochner/FHRR` vectors on `S^{D-1}` and grounds universal `X` variables purely in vector space.

To prevent template memorization on `ProofWriter Standard`, training uses **65% on-the-fly Lexical OOD Replacement** (swapping content nouns/adjectives/verbs for unseen random pseudo-words & multi-word noun phrases while preserving English syntax) and evaluates on three strict OOD stress tests (`results/phase11_brick1_zero_llm_results.json`, [`experiments/phase11_brick1_span_vsa_encoder.py`](experiments/phase11_brick1_span_vsa_encoder.py)):

| System (`ProofWriter-510`, `test n = 510`) | Params | `LLM?` | Overall | `Standard` | `Random-OOD-Swap` *(n=276)* | `BirdsElec_OOD` *(0-shot)* | `NatLang` | `Unknown` | `ms/task` | `tok/task` |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Qwen2.5-3B CoT (4-shot, NF4)` | 3,000M | Yes | 51.0% | 47.1% | — | 63.3% | 50.0% | 27.1% | 475 | 50.0 |
| `Qwen2.5-3B + Soft VSA Cosine-FC` | 3,000M | Yes | 73.3% | 92.4% | — | 100.0% | 15.4% | 97.6% | 1469 | 108.9 |
| **`Brick1 ZeroShot` (Std-only train + Lexical OOD)** | **16.1M** | **No (0%)** | **76.9%** | **100.0%** | **100.0%** *(+0.0 pp)* | **100.0%** | 13.2% | **100.0%** | **20** | **0.0** |
| **`Brick1 MultiStyle` (Std+NatLang + Lexical OOD)** | **16.1M** | **No (0%)** | **82.4%** | **100.0%** | **100.0%** *(+0.0 pp)* | 63.3% | **60.3%** | **100.0%** | **20** | **0.0** |

#### Strict Anti-Memorization & OOD Findings (Phase 11)
1. **Zero vocabulary memorization (`100.0%` on `Random Crypto-Entity/Pred Swap`):** replacing every entity, animal, and adjective in `Standard` (`n = 276`) with unseen OOD crypto-tokens (`Zorv-9X`, `Ксенон-77`, `blorfic`, `kraxen`) produces **`100.0%` accuracy (`delta = +0.0 pp`)** for BOTH models.
2. **True Zero-Shot domain transfer (`100.0%` on `BirdsElec_OOD`):** `Brick1 ZeroShot` (trained with `0` `birds-electricity` examples and `0` `NatLang` examples) solves **`98/98 = 100.0%`** of `BirdsElec_OOD` (`the light bulb`, `runs through the circuit`, `has the switch`) and hits **`D5 = 88.2%`**, beating `Qwen2.5-3B 4-shot CoT (51.0%)` by **`+25.9 pp`** (`195:63`, McNemar `p < 1e-6`) while being **`186x` smaller** and **`24x` faster**.
3. **Standalone Multi-Style superiority (`82.4%` overall, `60.3%` on `NatLang`):** adding 0-LLM `NatLang` train spans lifts `NatLang_Prose` from `13.2%` to **`60.3%`** (**`+10.3 pp` over `Qwen2.5-3B 4-shot CoT`** at `50.0%`, **`+44.9 pp` over `Qwen2.5-3B + VSA`** at `15.4%`) and overall `ProofWriter-510` to **`82.4%`** (**`+31.4 pp` over `3B 4-shot CoT`**, `207:47`, `p < 1e-6`; **`+9.1 pp` over `3B + VSA`**) with **`Unknown = 100.0%`**, `0` generated tokens, and `20 ms/task`.
4. **Honest trade-off observed:** mixing 50% single-word-predicate `NatLang` prose caused `Brick1 MultiStyle` to occasionally drop the noun `"battery"` (suffix `-ry` resembling `NatLang` names `Harry`/`Gary`) in `"The circuit has the battery."`, lowering `BirdsElec_OOD` from `100.0%` to `63.3%` — a clean target for future multi-domain balancing without peeking at test.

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

## Phase 8B, 9 & 10: Human-Written `FOLIO`, 2-ary Relational FHRR (`P(x, y)`), and Label-Free QLoRA System-1

All numbers below come directly from [`results/phase8b_folio_human_results.json`](results/phase8b_folio_human_results.json), [`results/phase9_disjunctive_boundary_results.json`](results/phase9_disjunctive_boundary_results.json), and [`results/phase10_relational_folio_results.json`](results/phase10_relational_folio_results.json). Every threshold (`tau` in the physical proof region `[-9.95, -7.50]` and `contra_cos_threshold`) is calibrated **strictly on `val = 60`** with `0` story overlap with `test = 203` or `train`.

### `FOLIO-203` Progression (`test n = 203` Official Validation Split, `Qwen2.5-3B-Instruct` NF4)

| System (`FOLIO test n = 203`) | Overall | `True / False / Unknown` | `ms/task` | `tok/task` |
|---|---:|---|---:|---:|
| `Qwen2.5-3B Direct (0-shot)` | 53.7% | `54.2 / 46.8 / 59.4%` | 45.0 | 2.0 |
| `Qwen2.5-3B CoT (0-shot)` | 49.8% | `56.9 / 22.6 / 66.7%` | 809.0 | 176.8 |
| `Qwen2.5-3B Direct (4-shot)` | 51.7% | `61.1 / 45.2 / 47.8%` | 77.1 | 2.0 |
| **`Qwen2.5-3B CoT (4-shot)`** | **62.1%** | `84.7 / 72.6 / 29.0%` | 574.1 | 59.4 |
| `Phase 8B: 1-sent unary + Hopfield GD (Legacy)` | 36.0% | `4.2 / 4.8 / 97.1%` | 922.2 *(Sys2: 74)* | 75.2 *(175 unam.)* |
| `Phase 9A: 1-sent unary + P=>Q + Disj/Reductio VSA` | 42.4% | `40.3 / 21.0 / 63.8%` | 1912.5 | 174.7 *(unam.)* |
| **`Phase 10: Label-Free QLoRA 3B + 2-ary VSA (ByteJL, 0 emb weights)`** | **58.6%** | **`43.1 / 35.5 / 95.7%`** | 827.1 *(Sys2: 27.6)* | **53.5** *(124.5 unam.)* |
| `Phase 10: Label-Free QLoRA 3B + 2-ary VSA (Qwen3-Emb)` | 56.2% | `43.1 / 38.7 / 85.5%` | 830.4 *(Sys2: 27.2)* | 53.5 *(124.5 unam.)* |
| `[Upper Bound] Gold FOL + 2-ary VSA (ByteJL, 0 weights)` | **71.9%** | `59.7 / 56.5 / 98.6%` | 47.7 *(Sys2: 47.7)* | 0.0 |
| `[Upper Bound] Gold FOL + 2-ary VSA (Qwen3-Emb)` | 70.4% | `63.9 / 58.1 / 88.4%` | 48.6 *(Sys2: 44.9)* | 0.0 |

#### Key Verified Findings Across Phases 9 & 10
1. **Why Phase 10 jumped `+22.6 pp` on `FOLIO-203` (`36.0% -> 58.6%`) with ZERO label supervision:**
   - Official `FOLIO` (`validation n = 203`) uses binary/n-ary relational predicates `P(x, y)` in **`88.2%`** of problems (`50.2%` `∃x`, `33.5%` `XOR`, `27.1%` `OR`; only `24/203` are purely unary).
   - Extending `FHRRAtomProjector` to **2-ary relational phase-binding** `(subj, pred, obj, pol)` (`theta = W_s s + W_p p + W_o o + W_pol pol`, orthogonalizing `P(A, B)` vs `P(B, A)` and `NOT P(A, B)`) + refutation-based k-ary Unit Propagation and active 2-level DPLL Case-Splitting ([`ebt_jepa/relational_fol.py`](ebt_jepa/relational_fol.py)) solves **`71.9%`** of all `203` official Gold FOL problems (`Unknown = 98.6%`, `47.7 ms/task`, `0` weights).
   - Training a tiny `r = 8` (`15.0M` params, `4.66 GB` peak VRAM) **label-free QLoRA adapter** strictly on clean `FOLIO train` minus `val=60` (`318` stories, `0` overlap with `val`/`test`, **zero `True/False/Unknown` labels seen during training**) lifts end-to-end `FOLIO-203` to **`58.6%`** (`100%` parseable FOL, **`53.5` per-story amortized tok/task** — fewer tokens than `3B 4-shot CoT`'s `59.4 tok/task`!).
   - **Precision vs Recall trade-off vs `3B 4-shot CoT`:** `58.6%` vs `62.1%` is statistically indistinguishable overall (**McNemar exact `p = 0.582`, `56` VSA-only wins vs `63` CoT-only wins**), while **VSA achieves `95.7%` honest `Unknown` refusal vs `29.0%` for `3B 4-shot CoT` (`+66.7 pp`!)**.
2. **Phase 9C — Zero-Token Asymmetric Short-Attractor Hopfield Cleanup on `ProofWriter NatLang-136`:**
   - Snapping verbose literary predicates (`has been blue`, `has red body`, `is known to be blue`) to their nearest compact episode anchor (`<= 2` words) in `Qwen3-Embedding-0.6B` space (strictly `val`-calibrated `snap_thr = 0.76`, `0` extra LLM tokens, `+0.2 ms/task`) lifts `NatLang-136` from **`38.2%` -> `44.1%`** (**`+5.9 pp`**, **`8` wins vs `0` losses, McNemar exact `p = 0.0078`**, keeping **`Unknown = 94.4%`** vs `27.8%` for `3B 4-shot CoT` at `50.0%`).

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
| **8B** | Human-written `FOLIO` (`val=60, test=203`) | Exposed isolated 1-sentence parse & non-Horn boundary (`36.0%` vs `3B Direct 53.7%`) | [`phase8b_folio_human.py`](experiments/phase8b_folio_human.py) / [`phase8b`](results/phase8b_folio_human_results.json) |
| **9** | Disjunctive/Reductio VSA + Boundary Isolation (`FOLIO` & `NatLang`) | `FOLIO` E2E `36.0% -> 42.4%`, Gold-FOL unary `75.0%`, `88.2%` FOLIO is binary `P(x,y)`; **NatLang Asym-Cleanup `38.2% -> 44.1%` (`8:0`, `p=0.0078`)** | [`phase9_disjunctive_boundary_audit.py`](experiments/phase9_disjunctive_boundary_audit.py) / [`phase9`](results/phase9_disjunctive_boundary_results.json) |
| **10** | **2-ary Relational FHRR `P(x, y)` + Label-Free QLoRA `3B` on `FOLIO-203`** | **`58.6%` (`+22.6 pp` vs Phase 8B, `Unknown=95.7%` vs `29.0%` for 4-shot CoT, `53.5` tok/task, `p=0.582` parity with 4-shot CoT `62.1%`)**; **Gold-FOL 2-ary VSA = `71.9%` (`48 ms`, `0` weights)** | [`phase10_relational_folio_qlora.py`](experiments/phase10_relational_folio_qlora.py) / [`phase10`](results/phase10_relational_folio_results.json) |
| **11** | **Brick 1: Standalone `16.1M` `ByteSpanVSAEncoder` (`0%` LLM, `0` tokens, `20 ms`)** | **`82.4%` on `ProofWriter-510`** (`+31.4 pp` vs `3B 4-shot CoT`, `p<1e-6`, `NatLang=60.3%`, `Unknown=100%`); **ZeroShot Std-only: `100.0%` `BirdsElec_OOD`, `100.0%` `Random-OOD-Swap` (`+0.0 pp` drop)** | [`phase11_brick1_span_vsa_encoder.py`](experiments/phase11_brick1_span_vsa_encoder.py) / [`phase11`](results/phase11_brick1_zero_llm_results.json) |
| **12** | **Brick V: Editable Scalable VSA Memory (`100 -> 50,000` facts, `0%` LLM, `<8–15 ms`)** | **`91.7%` vs `3B Full-Ctx CoT (29.2%)`, `RAG Full-KB (34.3%)`, `RAG Oracle-Rules (63.9%, p=2.3e-7)`, `ExactSym (83.3%, p=0.0039)`**; **`100.0%` at `50,000` facts + `500` rules (`7.69 ms`, `99.1 MB`, `0.06 ms` rollback)**; **Real `ProofWriter` in 10K haystack: `99.0%` (`17.8 ms`)** | [`phase12_brick_v_editable_vsa_memory.py`](experiments/phase12_brick_v_editable_vsa_memory.py) / [`phase12`](results/phase12_brick_v_editable_vsa_memory_results.json) |
| **13** | **Brick B: Self-Play Amortized GNN + RMS-Nesterov IRED-EBM (`0.34M`, OOD `N=24..48` Weighted CSP)** | **`100.0%` OOD feas (`soft=58.38`, `N=48: 80.24`)** beating **`Qwen2.5-3B (0%, 45:0)`**, **`AR-BoN32 (0%, 150:0)`**, **`Cosine-FC (0%)`**, **`Min-Conflicts (150:0)`**, **`SA-CPU (143:6)`**, **`GPU-Gibbs-SA (137:11, 3x faster)`**, **`DSATUR-25ms (127:18)`**, and **`Pure Physics IRED` (`T=12: 117:33, p<1e-6; T=45: 87:58, p=0.0197`)** | [`phase13_brick_b_neural_ired_csp.py`](experiments/phase13_brick_b_neural_ired_csp.py) / [`phase13`](results/phase13_brick_b_neural_ired_csp_results.json) |
| **14** | **Unified 0%-LLM Cognitive Core (`16.42M`: Bricks 1 + V + B, `0` tokens)** | **`100.0%` PolicyExact & `100.0%` E2E Feas (T1 & T2)** vs **`Qwen2.5-3B (0.0%, 40:0, 30x faster)`** and all 3 ablations (`No Brick B 0%`, `No 1+V 5%`, `Frozen Mem T2 40%`); **`100.0%` at `OOD N=24, 32` inside `10,000`-fact memory (`19.6 MB`, `0.12 ms` rollback)** | [`phase14_unified_zero_llm_core.py`](experiments/phase14_unified_zero_llm_core.py) / [`phase14`](results/phase14_unified_zero_llm_core_results.json) |
| **15** | **Brick 1 v2: Standalone `16.69M` 2-ary `RelationalFOLSpanEncoder` (`P(x,y)`, `∀/∃/⊕`, `0` tok)** | **`RelFOL-OOD-180` (100% unseen crypto-vocab): `100.0%` vs `Qwen2.5-3B (72.2%, 50:0, p<1e-6, 40 ms)`**; **Official `FOLIO-203`: `36.5%` (`100%` parse_ok, `0` tok, `79 ms`)** isolating isolated-sentence span drift vs Phase 10 Whole-Story QLoRA `58.6%` | [`phase15_brick1_v2_relational_fol.py`](experiments/phase15_brick1_v2_relational_fol.py) / [`phase15`](results/phase15_brick1_v2_relational_fol_results.json) |
| **16** | **Dual-Process 0%-AR-LLM Core: Whole-Story Coref VSA (`S2`) + Non-AR Latent Energy (`S1`, `0` tok)** | **3-Bench Macro (`893` Qs): `Dual = 79.3%` (`Pooled 76.1%`, `57 ms`, `0` tok)** beating **`System 1 Only (55.2%, 301:71, p=8.1e-35)`**, **`System 2 Only (71.2%, 74:35, p=2.4e-4)`**, and **`Qwen2.5-3B CoT (61.8%)`** (`FOLIO-203`: `S1 70.0%` / `Dual 66.0%` vs `3B CoT 62.1%`; `RelFOL-OOD-180`: `100.0%`; `ProofWriter-510`: `71.8%`) | [`phase16b_dual_process_vsa_system1.py`](experiments/phase16b_dual_process_vsa_system1.py) / [`phase16b`](results/phase16b_dual_process_results.json) |

## Quickstart

```bash
# 1. Instant zero-weight CLI demo (True, False, Unknown — runs in <0.2s on CPU with traced proofs)
python -X utf8 -u solve.py --demo

# 1b. Run the Phase 14 Unified 0%-LLM Core demo (Bricks 1 + V + B: text -> 2-hop bans -> EBM schedule -> live edit -> rollback)
python -X utf8 -u solve.py --unified-demo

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

- [`ebt_jepa/`](ebt_jepa/): core library (`fhrr.py` with unary & 2-ary `P(x,y)` Bochner/FHRR binding, `hopfield_dag.py` with default `solve_single_goal_cosine_fc` + `solve_disjunctive_cosine_fc` + legacy `HopfieldHornDAGPlanner`, `grounding.py`, `relational_fol.py`, `slot_encoder.py` Brick 1 standalone 16M `ByteSpanVSAEncoder`, `relational_slot_encoder.py` Brick 1 v2 `16.7M` 2-ary `RelationalFOLSpanEncoder`, `whole_story_fol_encoder.py` Phase 16A `ModernBERT-base` whole-story coreference FOL encoder, `dual_process.py` Phase 16B `System1LatentEnergy` + `DualProcessVSACore`, `vsa_memory.py` Brick V `EditableVSAMemory` for 10K–50K+ dynamic facts, `ebm_csp.py` Brick B `0.34M` `NeuralEnergyCSPPlanner` + RMS-Nesterov IRED-EBM, `unified_core.py` Phase 14 `UnifiedCognitiveCore` stitching Bricks 1 + V + B, `pipeline.py`).
- [`solve.py`](solve.py): standalone CLI (`--demo`, `--unified-demo`, `--backend cosine_fc | hopfield_gd`, canonical or `--use-qwen` free-form English).
- [`tests/`](tests/): deterministic CPU `pytest` suite (`17` tests covering Byte-JL invariance, unary & 2-ary FHRR orthogonality, Cleanup, masked Horn padding, 5-hop DAG traced proofs, `P => Q` soundness, disjunctive unit propagation/case-splitting/reductio + consistency guard, 2-ary FOL refutation, Brick 1 16M encoder + OOD vector grounding, Brick V 10K editable VSA memory + belief revision + rollback, Brick B size-invariant EBM-CSP + Brick V->B bridge, Phase 14 Unified 0%-LLM Core end-to-end cycle, Phase 15 Brick 1 v2 2-ary relational FOL span encoder + compiler, Phase 16A whole-story Schema v2 compiler + average-linkage coreference clustering, Phase 16B `DualProcessVSACore` epistemic S2->S1 routing, and CLI smoke).
- [`experiments/`](experiments/): immutable Phase 1–16 reproduction scripts ([`phase8a_fair_audit.py`](experiments/phase8a_fair_audit.py), [`phase9_disjunctive_boundary_audit.py`](experiments/phase9_disjunctive_boundary_audit.py), [`phase10_relational_folio_qlora.py`](experiments/phase10_relational_folio_qlora.py), [`phase11_brick1_span_vsa_encoder.py`](experiments/phase11_brick1_span_vsa_encoder.py), [`phase12_brick_v_editable_vsa_memory.py`](experiments/phase12_brick_v_editable_vsa_memory.py), [`phase13_brick_b_neural_ired_csp.py`](experiments/phase13_brick_b_neural_ired_csp.py), [`phase14_unified_zero_llm_core.py`](experiments/phase14_unified_zero_llm_core.py), [`phase15_brick1_v2_relational_fol.py`](experiments/phase15_brick1_v2_relational_fol.py), [`phase16_whole_story_non_ar_folio.py`](experiments/phase16_whole_story_non_ar_folio.py), [`phase16b_dual_process_vsa_system1.py`](experiments/phase16b_dual_process_vsa_system1.py)).
- [`results/`](results/): verified JSON benchmark logs (`*.pt` checkpoints and large LLM caches are gitignored).
