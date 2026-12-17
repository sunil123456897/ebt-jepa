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
| **7** | **Real `tasksource/proofwriter` OWA** (`val=45`, `test=116`) | **`77.6%`** vs `Qwen2.5-1.5B Direct (61.2%)` and `CoT (50.9%)`; **beat exact Symbolic Oracle on `BirdsElec_OOD` (`93.2%` vs `81.8%`) and `False` (`78.9%` vs `65.8%`)** | [`phase7_real_proofwriter.py`](experiments/phase7_real_proofwriter.py) / [`phase7`](results/phase7_real_proofwriter_results.json) |

### Phase 7 Head-to-Head on Real `tasksource/proofwriter` (`test n = 116`)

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
