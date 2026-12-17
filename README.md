# EBT-JEPA: Continuous Hopfield-IRED + FHRR/Cleanup Reasoning

Continuous Energy-Based System-2 reasoning over latent proposition spaces (`0` graph parameters, `0` BFS/Prolog, `0` BPE in the core algebra). Combines **Good-View JEPA** (`SIGReg + Cov(z) = I`), **Episodic Hopfield Cleanup Memory**, **Bochner / FHRR Phase-Binding**, and **Riemannian Hopfield-IRED Horn-DAG planning** with automatic unknown proof-depth selection (`S*`) and honest open-world refusal (`Unknown` / `UNPROVABLE`).

## Core Architecture

```text
Free-form Text (System-1)        Continuous VSA Geometry             Continuous System-2 (0 BFS/Prolog)
-------------------------        -----------------------             ----------------------------------
1-sentence local parser     -->  Slot Embeddings (Byte-JL or    -->  HopfieldHornDAGPlanner (S^{D-1})
(zero multi-step chaining)       Qwen3-Embedding-0.6B)               - Symmetrized Horn hyperedges A^B->C
                                       |                             - Pairwise bridge (kills saddles)
                                 1-Step Episodic Hopfield Cleanup    - Exact masked log|K_avail|/beta
                                 (snaps surface drift -> cos ~ 1.0)  - Auto-depth S* = argmin(E/S + lam*S)
                                       |                             - Tests Q & NOT Q -> True / False / Unknown
                                 Bochner / FHRR Phase-Binding
                                 cos(Q, NOT Q): +0.861 -> -0.040
                                 cos(Role-Swap): +0.56  -> ~0.00
```

## Verified Results Ledger (Phases 1–7)

All numbers below come directly from logged JSON artifacts in [`results/`](results/) produced by the scripts in [`experiments/`](experiments/).

| Phase | Milestone / Question | Key Verified Result | Script / Protocol |
|---:|---|---|---|
| **1** | Bare `EBT_v1` vs `AR` vs `Bi-JEPA` on 6x6 world | Exposed spherical local minima (`29.7% / 10.9% / 4.7%`), still beat `Bi-JEPA` on hard forks & OOD | [`run_exp.py`](experiments/run_exp.py) / [`phase1`](results/phase1_ebt_jepa_results.json) |
| **2 & 2.5** | IRED annealing + Fairness Audit vs `AR BoN-32` | `IRED-EBT (413K)`: `91.4% / 85.9% / 78.9% / 66.0%`; `Bi+IRED (M=4, 1.18 ms)` beat `AR BoN-32 + IRED Scorer` | [`phase2_ired_ebt.py`](experiments/phase2_ired_ebt.py) / [`phase25`](results/phase25_fairness_audit.json) |
| **3** | Continuous Hopfield on unseen random graphs | Pure 1-Hop (`0` graph params, `3.7 ms`) beat 1+2+3-Hop: `U1=96.2%`, `U3_Forb=78.8%`, `RU->EN=75.6%` | [`phase3_hopfield_ebm.py`](experiments/phase3_hopfield_ebm.py) / [`phase3`](results/phase3_hopfield_ebm_results.json) |
| **4** | Non-linear Horn-DAGs (`A ^ B -> C`) | `PairBridge` (`+18..19.5 pp`) + warm `beta=4.0` (`H4`: `36.7% -> 64.1%`): `H1=100%`, `H2=96.9%`, `H3=92.2%`, `RU=75.0%` | [`phase4_horn_dag_ebm.py`](experiments/phase4_horn_dag_ebm.py) / [`phase4`](results/phase4_horn_dag_results.json) |
| **4.5** | Unknown depth `S in {1..4}` + adversarial `UNPROVABLE` | After fixing rule-padding mask + `log|K_avail|/beta`: **`Test_EN OverallExact=96.9%`** (`AUROC=0.9739`, `S1/S2/S3=100%`, `UnprovRefuse=100%`), `RU->EN=80.9%` | [`phase45_auto_depth_and_unprovable.py`](experiments/phase45_auto_depth_and_unprovable.py) / [`phase45`](results/phase45_auto_depth_unprovable.json) |
| **5** | Dual-Channel `z_sem + z_sym (HRR + FHRR)` on OOD text | `100.0%` Role-Swap (`ID`, `EN<->RU`, `OOD`), `100%` (`36/36`) Holographic Unbinding decoding, E2E OOD Horn-DAG `85.4%` (`UnprovRefuse=100%`, `z_sem_only=47.1%`) | [`phase5_text_role_binding.py`](experiments/phase5_text_role_binding.py) / [`phase5`](results/phase5_text_role_binding_results.json) |
| **6 & 6.5** | Messy text (synonyms, negation, coref) + VSA Cleanup | Pure-tensor `Coref-JL` (`cos=0.915` on unseen OOD pronouns); 1-step Episodic Hopfield Cleanup before FHRR lifted E2E `61.3% -> 75.0%` (`+13.7 pp`, `AUROC 0.709 -> 0.819`, `0` params) | [`phase65_cleanup_fhrr.py`](experiments/phase65_cleanup_fhrr.py) / [`phase65`](results/phase65_cleanup_fhrr_results.json) |
| **7** | **Real `tasksource/proofwriter` OWA pilot** (`val=45`, `test=116`) | **`77.6%`** vs `Qwen2.5-1.5B Direct (61.2%)` and `CoT (50.9%)`; **beat exact Symbolic Oracle on `BirdsElec_OOD` (`93.2%` vs `81.8%`) and `False` (`78.9%` vs `65.8%`)** | [`phase7_real_proofwriter.py`](experiments/phase7_real_proofwriter.py) / [`phase7`](results/phase7_real_proofwriter_results.json) |
| **8A** | **Scaled `ProofWriter-510`** (`1.5B` & `3B`, exact `170/170/170`, Iterative Commit-Cycle) | **`Qwen2.5-3B + EBT-JEPA = 72.5%`** vs **`3B Direct (38.6%, +33.9 pp)`** & **`3B CoT (46.1%, +26.4 pp)`** (`D5 = 68.6%`, `BirdsElec = 100.0%`, `Standard = 90.6%`, `Unknown = 97.6%`, `Sys2 = 113 ms/task`, **`2.7x` fewer amortized tokens than CoT**); **`1.5B + EBT-JEPA = 67.1%` beat the `66.5%` Symbolic Ceiling overall!** | [`phase8a_proofwriter_500.py`](experiments/phase8a_proofwriter_500.py) / [`phase8a`](results/phase8a_proofwriter_500_results.json) |
| **8B** | **Human-written `FOLIO`** (`val=60`, `test=203`, `1.5B` & `3B`) | Exposed exact architectural boundary: isolated 1-sentence 3B parsing disconnects `96%` of human FOLIO stories (`Symbolic Ceiling = 35.5%`, `EBT-JEPA = 36.0%` vs `3B Direct = 53.7%`, `CoT = 49.8%`) | [`phase8b_folio_human.py`](experiments/phase8b_folio_human.py) / [`phase8b`](results/phase8b_folio_human_results.json) |

### Phase 8A: Scaled `ProofWriter-510` (`test n = 510`, Same-Model `1.5B` & `3B` + Latency/Tokens)

Strictly balanced real `tasksource/proofwriter` test set: **`170 True / 170 False / 170 Unknown`**, **`102` per depth `D0 / D1 / D2 / D3 / D5`**, spanning `Standard (n=276: 62T/62F/152U)`, `BirdsElec_OOD (n=98: 49T/49F/0U)`, and `NatLang_Prose (n=136: 59T/59F/18U)`. Threshold `tau` calibrated strictly on separate `val (n=60)` via Neyman-Pearson (`val Unknown recall >= 90%`).

| System (`test n = 510`) | Overall | `True / False / Unknown` | `D0 / D1 / D2 / D3 / D5` | `Standard` | `BirdsElec_OOD` | `NatLang` | `ms/task` | `tok/task` |
|---|---:|---|---|---:|---:|---:|---:|---:|
| `Qwen2.5-1.5B Direct` | 54.9% | `66.5 / 96.5 / 1.8%` | `59.8 / 64.7 / 54.9 / 54.9 / 40.2` | 34.1% | 98.0% | 66.2% | 26 | 2.0 |
| `Qwen2.5-1.5B CoT` | 49.0% | `45.3 / 10.0 / 91.8%` | `53.9 / 62.7 / 43.1 / 47.1 / 38.2` | 60.5% | 39.8% | 32.4% | 62 | 7.6 |
| **`Qwen2.5-1.5B + EBT-JEPA (Ours)`** | **67.1%** | **`50.0 / 51.2 / 100.0%`** | **`95.1 / 91.2 / 50.0 / 43.1 / 55.9`** | **86.2%** | **87.8%** | 13.2% | 490 *(Sys2: 117)* | 66.8 *(234 unam.)* |
| `Qwen2.5-1.5B [Ceiling] Symbolic` | 66.5% | `51.8 / 48.2 / 99.4%` | `95.1 / 91.2 / 43.1 / 43.1 / 59.8` | 87.3% | 81.6% | 13.2% | 372 | 66.8 |
| `Qwen2.5-3B Direct` (NF4 4-bit) | 38.6% | `32.9 / 22.4 / 60.6%` | `59.8 / 52.0 / 22.5 / 24.5 / 34.3` | 44.6% | 52.0% | 16.9% | 50 | 2.0 |
| `Qwen2.5-3B CoT` (NF4 4-bit) | 46.1% | `40.0 / 20.0 / 78.2%` | `52.9 / 50.0 / 45.1 / 44.1 / 38.2` | 54.0% | 41.8% | 33.1% | 698 | 184.6 |
| **`Qwen2.5-3B + EBT-JEPA (Ours)`** | **72.5%** | **`59.4 / 60.6 / 97.6%`** | **`98.0 / 100 / 52.0 / 44.1 / 68.6`** | **90.6%** | **100.0%** | **16.2%** | 931 *(Sys2: 113)* | **68.2** *(240 unam.)* |
| `Qwen2.5-3B [Ceiling] Symbolic` | 72.9% | `60.6 / 60.6 / 97.6%` | `99.0 / 100 / 51.0 / 44.1 / 70.6` | 91.7% | 100.0% | 15.4% | 817 | 68.2 |

*Latency & token note:* `tok/task` and `ms/task` for `EBT-JEPA` show amortized sentence parsing across multi-question theories (`68.2 tok`, **`2.7x` fewer tokens than `3B CoT`'s `184.6 tok`**) alongside exact unamortized fresh-theory parsing (`234-240 tok`, `1,348-2,963 ms` when parsing every sentence one-by-one from scratch). Continuous Hopfield System-2 (with Iterative Commit-Cycle up to 4 waves, `S <= 2` per wave) takes **`113-117 ms/task`** (`0` LLM tokens).

### Phase 8B: Human-Written `FOLIO` (`test n = 203`, Official Validation Split)

Balanced human-authored First-Order Logic stories (`72 True / 62 False / 69 Unknown`, `val = 60` from train for `tau` calibration, classical FOL unary contrapositives `A => B` -> `NOT B => NOT A` enabled):

| System (`FOLIO test n = 203`) | Overall | `True / False / Unknown` | `ms/task` | `tok/task` |
|---|---:|---|---:|---:|
| `Qwen2.5-1.5B Direct` | 44.3% | `47.2 / 90.3 / 0.0%` | 26 | 2.0 |
| `Qwen2.5-1.5B CoT` | 45.8% | `40.3 / 14.5 / 79.7%` | 320 | 52.8 |
| `Qwen2.5-1.5B + EBT-JEPA` | 34.0% | `2.8 / 1.6 / 95.7%` | 400 *(Sys2: 74)* | 66.8 *(152 unam.)* |
| `Qwen2.5-1.5B [Ceiling] Symbolic` | 34.0% | `2.8 / 0.0 / 97.1%` | 320 | 66.8 |
| **`Qwen2.5-3B Direct`** | **53.7%** | **`54.2 / 46.8 / 59.4%`** | **45** | **2.0** |
| `Qwen2.5-3B CoT` | 49.8% | `56.9 / 22.6 / 66.7%` | 809 | 176.8 |
| `Qwen2.5-3B + EBT-JEPA` | 36.0% | `4.2 / 4.8 / 97.1%` | 922 *(Sys2: 74)* | 75.2 *(175 unam.)* |
| `Qwen2.5-3B [Ceiling] Symbolic` | 35.5% | `2.8 / 1.6 / 100.0%` | 841 | 75.2 |

#### Exact Architectural Boundaries Revealed Across Phases 7 & 8
1. **Where `EBT-JEPA` wins decisively (`ProofWriter-510`, `BirdsElec_OOD`, `Standard`):** when rules form a consistent Horn knowledge base (even with wording drift across sentences), `Cleanup + FHRR + Iterative Hopfield-IRED` hits **`72.5%`** on `3B` (**`+33.9 pp`** over `3B Direct`, **`+26.4 pp`** over `3B CoT`, `D0=98.0%`, `D1=100%`, `D5=68.6%`, `Standard=90.6%`, `BirdsElec_OOD=100.0%`, `Unknown=97.6%`) AND **`67.1%`** on `1.5B` — **outperforming the exact symbolic forward-chaining oracle (`66.5%`) overall on all 510 tasks** (`BirdsElec`: `87.8%` vs `81.6%`, `D2`: `50.0%` vs `43.1%`)!
2. **Why Iterative Commit-Cycle unlocked `D5` (`32.4% -> 68.6%` with `0` extra LLM tokens):** ProofWriter `QDep = 5` proofs with 2- and 3-premise rules require `6-10` sequential binary Horn firings. Running 1-to-4 continuous lemma-commit waves (`expand_continuous_lemmas`, pure vector cosine `>= 0.88` on `S^{D-1}`, no symbolic lookup) interleaved with `S <= 2` Hopfield-IRED passes solved `D5` cleanly in `113 ms/task` without blowing up the continuous optimization space.
3. **Why isolated 1-sentence Horn parsing fails on human-written `FOLIO` (`36.0%` EBT-JEPA / `35.5%` Symbolic vs `53.7%` 3B Direct):** (a) parsing each FOLIO sentence in isolation produces inconsistent free-form predicate strings across sentences (`96%` disconnected graphs even for the exact symbolic oracle!), and (b) `FOLIO` requires non-Horn First-Order Logic (`XOR` case-splitting, existential quantifiers `exists x`) plus implicit commonsense background knowledge. Solving `FOLIO` with a continuous EBM requires a **whole-story joint System-1 predicate canonicalizer** plus disjunctive (`A v B`) energy terms.

### Phase 7 Pilot on Real `tasksource/proofwriter` (`test n = 116`)

All systems below use the **exact same `Qwen/Qwen2.5-1.5B-Instruct`** backbone (`tau = -9.362` calibrated strictly on `val = 45` via Neyman-Pearson `val Unknown recall >= 90%`, zero test peeking).

- **Negation geometry on 116 real queries:** `Raw Qwen3-Embedding-0.6B cos(Q, NOT Q) = +0.861` -> `Cleanup + FHRR cos(Q, NOT Q) = -0.040`.

| System (`test n = 116`) | Overall | `True / False / Unknown` | `D0 / D1 / D2 / D3 / D5` | `Standard (n=49)` | `BirdsElec_OOD (n=44)` | `NatLang (n=23)` |
|---|---:|---|---|---:|---:|---:|
| `1. Qwen2.5-1.5B-Instruct (Direct)` | 61.2% | `84.2 / 100.0 / 2.5%` | `62.5 / 66.7 / 66.7 / 66.7 / 40.0` | 30.6% | 100.0% | 52.2% |
| `2. Qwen2.5-1.5B-Instruct (CoT)` | 50.9% | `55.3 / 5.3 / 90.0%` | `45.8 / 58.3 / 45.8 / 45.8 / 60.0` | 67.3% | 31.8% | 52.2% |
| `3. Sys1 + Raw Qwen3-Emb -> Hopfield` | 48.3% | `26.3 / 26.3 / 90.0%` | `100.0 / 45.8 / 25.0 / 29.2 / 40.0` | 91.8% | 9.1% | 30.4% |
| **`4. Sys1 + Cleanup+FHRR -> Hopfield (Ours)`** | **77.6%** | **`71.1 / 78.9 / 82.5%`** | **`100.0 / 100.0 / 79.2 / 75.0 / 25.0`** | **89.8%** | **93.2%** | 21.7% |
| `5. [Ceiling] Same Sys1 Parse -> Symbolic` | 79.3% | `71.1 / 65.8 / 100.0%` | `100.0 / 100.0 / 75.0 / 75.0 / 40.0` | 100.0% | 81.8% | 30.4% |

#### Honest Caveats & Methodology Notes
1. **`BirdsElec_OOD` class distribution (`n = 44`):** contains `22 True`, `22 False`, and **`0 Unknown`**. That is why `Qwen2.5-1.5B (Direct)` scored `100.0%` on `BirdsElec_OOD` while hallucinating on `97.5%` of `Unknown` questions (`Standard = 30.6%`). By contrast, `Ours` achieved `93.2%` on `BirdsElec_OOD` **simultaneously** with `89.8%` on `Standard` (`Unknown = 82.5%`) and outperformed the exact symbolic forward-chaining oracle on `BirdsElec_OOD` (`+11.4 pp`) and `False` (`+13.1 pp`) by absorbing minor wording drift (`the light bulb` vs `light bulb`, `is glowing` vs `glows`) via pretrained embeddings + Hopfield Cleanup.
2. **Pilot sample size (`test n = 116`):** balanced across `True (38) / False (38) / Unknown (40)` and `QDep in {0, 1, 2, 3, 5}`, intended as a verified pilot before scaling to `500+` problems and a second independent benchmark (`FOLIO` / `PrOntoQA`).
3. **`NatLang` / `D5` bottleneck:** `19/20` of `D5` tasks come from crowdsourced literary prose (`NatLang`), where the 1.5B sentence parser caps even the symbolic oracle at `30.4%`. Upgrading System-1 to a 3B+ parser is the direct next step.

## Quickstart

```bash
# 1. Instant zero-weight CLI demo (True, False, Unknown — runs in ~1s on CPU or CUDA)
python -X utf8 -u solve.py --demo

# 2. Solve free-form English theory with local Qwen2.5-1.5B + Qwen3-Embedding-0.6B + Hopfield System-2
python -X utf8 -u solve.py --use-qwen \
  --theory "The circuit has the switch. The switch is on. If the circuit has the switch and the switch is on then the circuit is complete." \
  --question "The circuit is not complete."

# 3. Run unit & integration test suite
python -m pytest tests/ -q
```

## Repository Layout

- [`ebt_jepa/`](ebt_jepa/): clean core library (`fhrr.py`, `hopfield_dag.py`, `grounding.py`, `pipeline.py`).
- [`solve.py`](solve.py): standalone CLI for structured canonical or free-form natural-language reasoning.
- [`tests/`](tests/): deterministic `pytest` suite verifying FHRR orthogonality, Cleanup recovery, masked Horn-DAG reasoning, `UNPROVABLE` refusal, and CLI smoke.
- [`experiments/`](experiments/): immutable Phase 1–7 reproduction scripts.
- [`results/`](results/): verified JSON benchmark logs (`*.pt` checkpoints are gitignored).
