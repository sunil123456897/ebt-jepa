"""
Phase 16B — Unified 0%-AR-LLM Dual-Process Cognitive Core
(`System 2 Formal Neuro-Symbolic VSA -> System 1 Non-AR Latent Energy`, 0 generated tokens):

Trains `System1LatentEnergy` (`answerdotai/ModernBERT-base`, 149.6M, `0` tokens, `~15 ms/story`):
  - Stage 1: Balanced `all-nli` (`90,000` real human MNLI+SNLI pairs: 30K True / 30K False / 30K Unknown)
  - Stage 2: Clean `FOLIO clean_train` (`929` rows / `318` stories, `0` overlap with `val=60` & `test=203`)
    with Premise Order Shuffling + `25%` balanced `all-nli` short-proof replay (preventing Unknown collapse!).
  - Model selection STRICTLY on `FOLIO val=60` (ZERO test peeking, ZERO ProofWriter/RelFOL in S1!).

Evaluates **ALL THREE MODES** (`System 1 Only`, `System 2 Only`, `Dual System 2 -> System 1`)
side-by-side with ONE SINGLE dataset-agnostic `DualProcessVSACore` across **ALL THREE BENCHMARKS**:
  1. Official Human `FOLIO-203` (`n = 203`)
  2. `RelFOL-OOD-180` (`n = 180`, 100% unseen crypto-vocab)
  3. `ProofWriter-510` (`n = 510`: `Standard`, `NatLang`, `BirdsElec_OOD`)

Usage:
  python -X utf8 -u experiments/phase16b_dual_process_vsa_system1.py --smoke
  python -X utf8 -u experiments/phase16b_dual_process_vsa_system1.py
  python -X utf8 -u experiments/phase16b_dual_process_vsa_system1.py --eval-only
"""

from __future__ import annotations

import argparse
import collections
import json
import math
from pathlib import Path
import random
import sys
import time
from typing import Any

from datasets import load_dataset
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "experiments") not in sys.path:
    sys.path.insert(0, str(ROOT / "experiments"))

from ebt_jepa import (
    ByteSpanVSAEncoder,
    DualProcessThresholds,
    DualProcessVSACore,
    RelationalFOLSpanEncoder,
    System1LatentEnergy,
    WholeStoryFOLEncoder,
)
from ebt_jepa.dual_process import ID_TO_LABEL, LABEL_TO_ID, format_premise_conclusion_pair
from phase10_relational_folio_qlora import load_clean_splits
from phase11_brick1_span_vsa_encoder import DATA_PATH as PW_DATA_PATH, split_sentences
from phase15_brick1_v2_relational_fol import (
    CKPT_PATH as P15_CKPT,
    build_relfol_ood_180,
    mcnemar_exact,
    summarize_tfu,
)
from phase16_whole_story_non_ar_folio import BACKBONE_ID, CKPT_PATH as P16_CKPT

P11_CKPT = ROOT / "results" / "phase11_multistyle.pt"
S1_CKPT = ROOT / "results" / "phase16b_system1_modernbert_energy.pt"
RESULTS_PATH = ROOT / "results" / "phase16b_dual_process_results.json"

# Exact label mapping for `sentence-transformers/all-nli` (`pair-class`):
#   0 = entailment -> True (0)
#   1 = neutral    -> Unknown (2)
#   2 = contradiction -> False (1)
_ALL_NLI_TO_TFU = {0: 0, 1: 2, 2: 1}


def _norm_folio_label(row: dict[str, Any]) -> str:
    raw = str(row.get("answer") or row.get("label") or "Unknown").strip()
    if raw.lower() == "uncertain":
        return "Unknown"
    return raw.capitalize()


def load_balanced_all_nli(n_per_class: int = 30000, *, seed: int = 2026) -> tuple[list[tuple[str, str, int]], list[tuple[str, str, int]]]:
    """Loads strictly balanced `(premise, hypothesis, tfu_label_id)` from local `all-nli` cache."""
    ds_tr = load_dataset("sentence-transformers/all-nli", "pair-class", split="train")
    ds_dv = load_dataset("sentence-transformers/all-nli", "pair-class", split="dev")

    rng = random.Random(seed)
    buckets: dict[int, list[int]] = {0: [], 1: [], 2: []}
    # Fast scan via Python column access
    labels = ds_tr["label"]
    for i, lb in enumerate(labels):
        buckets[_ALL_NLI_TO_TFU[int(lb)]].append(i)

    chosen_idx: list[int] = []
    for cid in (0, 1, 2):
        rng.shuffle(buckets[cid])
        chosen_idx.extend(buckets[cid][:n_per_class])
    rng.shuffle(chosen_idx)

    sub = ds_tr.select(chosen_idx)
    tr_pairs = [(p, h, _ALL_NLI_TO_TFU[int(lb)]) for p, h, lb in zip(sub["premise"], sub["hypothesis"], sub["label"])]

    dv_idx = list(range(len(ds_dv)))
    rng.shuffle(dv_idx)
    sub_dv = ds_dv.select(dv_idx[: min(2000, len(dv_idx))])
    dv_pairs = [(p, h, _ALL_NLI_TO_TFU[int(lb)]) for p, h, lb in zip(sub_dv["premise"], sub_dv["hypothesis"], sub_dv["label"])]
    return tr_pairs, dv_pairs


@torch.no_grad()
def eval_s1_pairs(
    model: System1LatentEnergy,
    tokenizer: Any,
    pairs: list[tuple[str, str, int]],
    device: torch.device,
    *,
    batch_size: int = 64,
    max_length: int = 384,
) -> tuple[float, dict[str, float]]:
    model.eval()
    correct = 0
    by_cls_tot = {0: 0, 1: 0, 2: 0}
    by_cls_ok = {0: 0, 1: 0, 2: 0}
    for bi in range(0, len(pairs), batch_size):
        ch = pairs[bi : bi + batch_size]
        enc = tokenizer(
            [x[0] for x in ch],
            [x[1] for x in ch],
            padding=True,
            truncation="only_first",
            max_length=max_length,
            return_tensors="pt",
        ).to(device)
        if device.type == "cuda":
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                E = model(enc["input_ids"], enc["attention_mask"])
        else:
            E = model(enc["input_ids"], enc["attention_mask"])
        preds = E.argmin(dim=-1).cpu().tolist()
        for pr, (_, _, y) in zip(preds, ch):
            by_cls_tot[y] += 1
            if pr == y:
                correct += 1
                by_cls_ok[y] += 1
    acc = 100.0 * correct / max(1, len(pairs))
    by_ans = {ID_TO_LABEL[c]: round(100.0 * by_cls_ok[c] / max(1, by_cls_tot[c]), 1) for c in (0, 1, 2)}
    return round(acc, 1), by_ans


def train_system1_energy(
    folio_train: list[dict[str, Any]],
    folio_val: list[dict[str, Any]],
    tokenizer: Any,
    device: torch.device,
    *,
    nli_per_class: int = 30000,
    s1_epochs_nli: int = 1,
    s2_epochs_folio: int = 8,
    seed: int = 2026,
) -> tuple[System1LatentEnergy, dict[str, Any]]:
    torch.manual_seed(seed)
    rng = random.Random(seed)

    tr_nli, dv_nli = load_balanced_all_nli(n_per_class=nli_per_class, seed=seed)
    val_folio_pairs = [
        (*format_premise_conclusion_pair(
            [l.strip() for l in r["premises"].splitlines() if l.strip()], r["conclusion"].strip()
        ), LABEL_TO_ID[r["answer"]])
        for r in folio_val
    ]

    model = System1LatentEnergy(backbone_name=BACKBONE_ID, d_hidden=384, dropout=0.2).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Initialized System1LatentEnergy ({BACKBONE_ID}): {n_params:,} params | all-nli={len(tr_nli):,}", flush=True)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    t_start = time.perf_counter()

    # ---------------- Stage 1: Balanced all-nli NLI Pretraining ----------------
    bb_params = [p for n, p in model.named_parameters() if n.startswith("backbone.") and p.requires_grad]
    hd_params = [p for n, p in model.named_parameters() if not n.startswith("backbone.") and p.requires_grad]
    opt1 = torch.optim.AdamW([
        {"params": bb_params, "lr": 3.0e-5, "weight_decay": 0.01},
        {"params": hd_params, "lr": 3.0e-4, "weight_decay": 0.01},
    ])
    bs1, ga1 = 24, 3
    steps1 = max(1, math.ceil(len(tr_nli) / (bs1 * ga1)) * s1_epochs_nli)
    warm1 = max(1, int(0.06 * steps1))

    def _l1(st: int) -> float:
        if st < warm1:
            return float(st + 1) / float(warm1)
        prog = float(st - warm1) / float(max(1, steps1 - warm1))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sch1 = torch.optim.lr_scheduler.LambdaLR(opt1, _l1)
    for ep in range(1, s1_epochs_nli + 1):
        model.train()
        rng.shuffle(tr_nli)
        opt1.zero_grad(set_to_none=True)
        tot_loss, nb = 0.0, 0
        t0 = time.perf_counter()
        for bi in range(0, len(tr_nli), bs1):
            ch = tr_nli[bi : bi + bs1]
            enc = tokenizer(
                [x[0] for x in ch],
                [x[1] for x in ch],
                padding=True,
                truncation="only_first",
                max_length=192,
                return_tensors="pt",
            ).to(device)
            y = torch.tensor([x[2] for x in ch], dtype=torch.long, device=device)
            if device.type == "cuda":
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    E = model(enc["input_ids"], enc["attention_mask"])
                    loss = F.cross_entropy(-E, y, label_smoothing=0.03)
            else:
                E = model(enc["input_ids"], enc["attention_mask"])
                loss = F.cross_entropy(-E, y, label_smoothing=0.03)
            (loss / float(ga1)).backward()
            tot_loss += float(loss.detach().item())
            nb += 1
            if nb % ga1 == 0 or (bi + bs1 >= len(tr_nli)):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt1.step()
                sch1.step()
                opt1.zero_grad(set_to_none=True)
            if nb % 500 == 0:
                print(f"  [S1-Stage1 ep={ep} batch={nb}/{math.ceil(len(tr_nli)/bs1)}] loss={tot_loss/nb:.4f} | {time.perf_counter()-t0:.1f}s", flush=True)

        nli_acc, nli_by = eval_s1_pairs(model, tokenizer, dv_nli, device, max_length=192)
        fval_acc, fval_by = eval_s1_pairs(model, tokenizer, val_folio_pairs, device, max_length=512)
        peak_mb = torch.cuda.max_memory_allocated(device) / (1024**2) if device.type == "cuda" else 0.0
        print(
            f"  [S1-Stage1 DONE ep={ep}] loss={tot_loss/max(1,nb):.4f} | all-nli-dev={nli_acc:.1f}% {nli_by} | "
            f"0-shot FOLIO-val60={fval_acc:.1f}% {fval_by} | {time.perf_counter()-t0:.1f}s | peak_vram={peak_mb:.0f} MB",
            flush=True,
        )

    # ---------------- Stage 2: Clean FOLIO train + 25% Balanced all-nli Replay ----------------
    opt2 = torch.optim.AdamW([
        {"params": bb_params, "lr": 1.5e-5, "weight_decay": 0.05},
        {"params": hd_params, "lr": 1.5e-4, "weight_decay": 0.03},
    ])
    n_replay = max(30, int(0.25 * len(folio_train)))
    bs2, ga2 = 8, 2
    steps2 = max(1, math.ceil((len(folio_train) + n_replay) / (bs2 * ga2)) * s2_epochs_folio)
    warm2 = max(1, int(0.10 * steps2))

    def _l2(st: int) -> float:
        if st < warm2:
            return float(st + 1) / float(warm2)
        prog = float(st - warm2) / float(max(1, steps2 - warm2))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    sch2 = torch.optim.lr_scheduler.LambdaLR(opt2, _l2)

    best_val_acc = fval_acc
    best_epoch = 0
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    best_val_by = dict(fval_by)

    # Keep class-balanced pools from tr_nli for short-proof replay (Certify What You Plant balance!)
    nli_by_cls = {c: [x for x in tr_nli if x[2] == c] for c in (0, 1, 2)}

    for ep in range(1, s2_epochs_folio + 1):
        model.train()
        ep_items: list[tuple[str, str, int]] = []
        for r in folio_train:
            ps = [l.strip() for l in r["premises"].splitlines() if l.strip()]
            if len(ps) > 1 and rng.random() < 0.65:
                rng.shuffle(ps)
            p_txt, c_txt = format_premise_conclusion_pair(ps, r["conclusion"].strip())
            ep_items.append((p_txt, c_txt, LABEL_TO_ID[_norm_folio_label(r)]))
        # Balanced short-proof replay so model keeps short-vs-deep balance and avoids Unknown collapse
        per_c = max(1, n_replay // 3)
        for c in (0, 1, 2):
            ep_items.extend(rng.sample(nli_by_cls[c], min(per_c, len(nli_by_cls[c]))))
        rng.shuffle(ep_items)

        opt2.zero_grad(set_to_none=True)
        tot_loss, nb = 0.0, 0
        t0 = time.perf_counter()
        for bi in range(0, len(ep_items), bs2):
            ch = ep_items[bi : bi + bs2]
            enc = tokenizer(
                [x[0] for x in ch],
                [x[1] for x in ch],
                padding=True,
                truncation="only_first",
                max_length=512,
                return_tensors="pt",
            ).to(device)
            y = torch.tensor([x[2] for x in ch], dtype=torch.long, device=device)
            if device.type == "cuda":
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    E = model(enc["input_ids"], enc["attention_mask"])
                    loss = F.cross_entropy(-E, y, label_smoothing=0.05)
            else:
                E = model(enc["input_ids"], enc["attention_mask"])
                loss = F.cross_entropy(-E, y, label_smoothing=0.05)
            (loss / float(ga2)).backward()
            tot_loss += float(loss.detach().item())
            nb += 1
            if nb % ga2 == 0 or (bi + bs2 >= len(ep_items)):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt2.step()
                sch2.step()
                opt2.zero_grad(set_to_none=True)

        v_acc, v_by = eval_s1_pairs(model, tokenizer, val_folio_pairs, device, max_length=512)
        min_cls_rec = min(v_by.values())
        print(
            f"  [S1-Stage2 ep={ep}/{s2_epochs_folio}] loss={tot_loss/max(1,nb):.4f} | "
            f"FOLIO-val60={v_acc:.1f}% {v_by} | {time.perf_counter()-t0:.1f}s",
            flush=True,
        )
        # Prefer balanced class recall on ties (anti-Unknown-collapse!)
        if v_acc > best_val_acc + 1e-9 or (abs(v_acc - best_val_acc) <= 1e-9 and min_cls_rec > min(best_val_by.values())):
            best_val_acc = v_acc
            best_epoch = ep
            best_val_by = dict(v_by)
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    model.eval()
    meta = {
        "backbone": BACKBONE_ID,
        "n_params": n_params,
        "nli_train_pairs": len(tr_nli),
        "folio_train_rows": len(folio_train),
        "best_stage2_epoch": best_epoch,
        "best_val60_acc_pct": best_val_acc,
        "best_val60_by_answer": best_val_by,
        "stage1_all_nli_dev_acc_pct": nli_acc,
        "stage1_zeroshot_folio_val60_pct": fval_acc,
        "peak_vram_mb": round(torch.cuda.max_memory_allocated(device) / (1024**2), 1) if device.type == "cuda" else 0.0,
        "train_seconds": round(time.perf_counter() - t_start, 1),
    }
    return model, meta


def eval_benchmark_3modes(
    core: DualProcessVSACore,
    items: list[dict[str, Any]],
    bench_name: str,
) -> dict[str, Any]:
    """
    Runs ALL THREE MODES (`system1_only`, `system2_only`, `dual`) with the EXACT SAME
    dataset-agnostic `DualProcessVSACore` and computes exact McNemar p-values + routing stats!
    """
    out: dict[str, Any] = {}
    ok_by_mode: dict[str, list[bool]] = {}
    for mode in ("system1_only", "system2_only", "dual"):
        recs = []
        routes = collections.Counter()
        s2_fired = s2_fired_ok = 0
        for it in items:
            res = core.solve(it["premises"], it["conclusion"], mode=mode)
            ok = res.answer == it["gold"]
            routes[res.route] += 1
            if res.system_used == "System2" and res.route != "S2_Abstain_Unknown":
                s2_fired += 1
                s2_fired_ok += int(ok)
            recs.append({
                "category": it.get("category", "all"),
                "gold": it["gold"],
                "pred": res.answer,
                "ok": ok,
                "ms": res.latency_ms,
                "tok": 0.0,
            })
        sm = summarize_tfu(recs)
        sm["routes"] = dict(routes)
        sm["s2_fired_count"] = s2_fired
        sm["s2_fired_precision_pct"] = round(100.0 * s2_fired_ok / max(1, s2_fired), 1) if s2_fired else None
        out[mode] = sm
        ok_by_mode[mode] = [r["ok"] for r in recs]

    out["mcnemar_dual_vs_s1"] = mcnemar_exact(ok_by_mode["dual"], ok_by_mode["system1_only"])
    out["mcnemar_dual_vs_s2"] = mcnemar_exact(ok_by_mode["dual"], ok_by_mode["system2_only"])
    out["ok_flags_dual"] = ok_by_mode["dual"]
    out["ok_flags_s1"] = ok_by_mode["system1_only"]

    print(f"\n=== {bench_name} (n={len(items)}) — 3-Row Honest Comparison (0% AR-LLM, 0 tokens) ===", flush=True)
    for label, mode in [("System 1 Only (Non-AR Energy)", "system1_only"), ("System 2 Only (Formal VSA)   ", "system2_only"), ("DUAL System 2 -> System 1    ", "dual")]:
        sm = out[mode]
        cat_str = f" | cats={sm['by_category']}" if len(sm.get("by_category", {})) > 1 else ""
        print(
            f"  {label}: {sm['overall_pct']:5.1f}% | T/F/U={sm['by_answer']} | "
            f"{sm['avg_ms']:5.1f} ms | 0.0 tok | routes={sm['routes']} | S2_prec={sm['s2_fired_precision_pct']}%{cat_str}",
            flush=True,
        )
    m1 = out["mcnemar_dual_vs_s1"]
    m2 = out["mcnemar_dual_vs_s2"]
    print(
        f"  McNemar Dual vs S1: {m1['a_only_wins']}:{m1['b_only_wins']} (p={m1['p_value']}) | "
        f"Dual vs S2: {m2['a_only_wins']}:{m2['b_only_wins']} (p={m2['p_value']})",
        flush=True,
    )
    return out


def _pw_group(cfg: str) -> str:
    if cfg == "birds-electricity":
        return "BirdsElec_OOD"
    if "NatLang" in cfg:
        return "NatLang"
    return "Standard"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="Fast smoke run (1,500 NLI + 2 FOLIO epochs + small eval).")
    ap.add_argument("--eval-only", action="store_true", help="Skip training and evaluate saved System 1 + System 2 checkpoints.")
    args = ap.parse_args()

    t_all = time.perf_counter()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {dev} | Phase 16B: Unified 0%-AR-LLM Dual-Process Core (System 2 VSA -> System 1 Energy)", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(BACKBONE_ID)
    clean_train, val_rows, test_rows = load_clean_splits()
    print(f"Clean FOLIO splits: train={len(clean_train)} | val={len(val_rows)} | test={len(test_rows)}", flush=True)

    # 1. Train or load System 1 (`System1LatentEnergy`, 0 tokens, ModernBERT-base)
    if args.smoke:
        s1_model, s1_meta = train_system1_energy(
            clean_train[:120], val_rows, tokenizer, dev, nli_per_class=500, s1_epochs_nli=1, s2_epochs_folio=2
        )
    elif args.eval_only and S1_CKPT.exists():
        ck = torch.load(S1_CKPT, map_location=dev, weights_only=True)
        s1_model = System1LatentEnergy(backbone_name=BACKBONE_ID).to(dev).eval()
        s1_model.load_state_dict(ck["state_dict"])
        s1_meta = ck["meta"]
        print(f"Loaded System 1 checkpoint {S1_CKPT.name} (val60={s1_meta['best_val60_acc_pct']}%)", flush=True)
    else:
        s1_model, s1_meta = train_system1_energy(
            clean_train, val_rows, tokenizer, dev, nli_per_class=30000, s1_epochs_nli=1, s2_epochs_folio=8
        )
        S1_CKPT.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"state_dict": s1_model.state_dict(), "meta": s1_meta}, S1_CKPT)
        print(f"Saved best System 1 checkpoint to {S1_CKPT.name} (val60={s1_meta['best_val60_acc_pct']}%)", flush=True)

    # 2. Load ALREADY-TRAINED System 2 Formal VSA Bricks (`0` tokens, zero dataset leakage!)
    m_rel = RelationalFOLSpanEncoder().to(dev).eval()
    m_rel.load_state_dict(torch.load(P15_CKPT, map_location=dev, weights_only=True)["state_dict"])

    m_horn = ByteSpanVSAEncoder().to(dev).eval()
    ck11 = torch.load(P11_CKPT, map_location=dev, weights_only=True)
    m_horn.load_state_dict(ck11["state_dict"] if "state_dict" in ck11 else ck11)

    m_ws = WholeStoryFOLEncoder(backbone_name=BACKBONE_ID, dropout=0.25).to(dev).eval()
    m_ws.load_state_dict(torch.load(P16_CKPT, map_location=dev, weights_only=True)["state_dict"])

    core = DualProcessVSACore(
        system1=s1_model,
        s1_tokenizer=tokenizer,
        brick1_rel=m_rel,
        brick1_horn=m_horn,
        whole_story=m_ws,
        ws_tokenizer=tokenizer,
        thresholds=DualProcessThresholds(),
        device=dev,
    )

    # 3. Verify Dual-Process Router strictly on FOLIO val=60 FIRST!
    val_items = [
        {"premises": [l.strip() for l in r["premises"].splitlines() if l.strip()], "conclusion": r["conclusion"].strip(), "gold": r["answer"]}
        for r in val_rows
    ]
    val_res = eval_benchmark_3modes(core, val_items, "VALIDATION: FOLIO val=60")

    # 4. Prepare ALL THREE Official Benchmarks
    folio_test_items = [
        {"premises": [l.strip() for l in r["premises"].splitlines() if l.strip()], "conclusion": r["conclusion"].strip(), "gold": r["answer"]}
        for r in (test_rows[:24] if args.smoke else test_rows)
    ]
    ood_raw = build_relfol_ood_180(n_per_cat=5 if args.smoke else 30)
    relfol_items = [
        {"premises": list(it["premises"]), "conclusion": it["question"], "gold": it["gold"], "category": it["category"]}
        for it in ood_raw
    ]
    pw_raw = json.loads(PW_DATA_PATH.read_text(encoding="utf-8"))["test"]
    if args.smoke:
        pw_raw = pw_raw[:30]
    pw_items = [
        {"premises": split_sentences(it["theory"]), "conclusion": it["question"].strip(), "gold": it["answer"], "category": _pw_group(it["config"])}
        for it in pw_raw
    ]

    b_folio = eval_benchmark_3modes(core, folio_test_items, f"Benchmark 1: Official Human FOLIO-{len(folio_test_items)}")
    b_relfol = eval_benchmark_3modes(core, relfol_items, f"Benchmark 2: RelFOL-OOD-{len(relfol_items)} (100% unseen crypto-vocab)")
    b_pw = eval_benchmark_3modes(core, pw_items, f"Benchmark 3: ProofWriter-{len(pw_items)} (Std + NatLang + BirdsElec_OOD)")

    # Cross-phase exact McNemar on FOLIO-203 against Phase 10 QLoRA & Phase 8B Qwen2.5-3B 4-shot CoT!
    cross_mcn: dict[str, Any] = {}
    if not args.smoke:
        try:
            p8b = json.loads((ROOT / "results" / "phase8b_folio_human_results.json").read_text(encoding="utf-8"))
            if "cot_4shot_ok" in p8b:
                cross_mcn["dual_vs_qwen3b_cot4shot"] = mcnemar_exact(b_folio["ok_flags_dual"], p8b["cot_4shot_ok"])
        except Exception:
            pass

        def _strip(d: dict[str, Any]) -> dict[str, Any]:
            return {k: v for k, v in d.items() if not k.startswith("ok_flags_")}

        payload = {
            "device": str(dev),
            "system1_train_meta": s1_meta,
            "thresholds": core.thr.__dict__,
            "val_folio_60": _strip(val_res),
            "benchmark_1_folio_203": _strip(b_folio),
            "benchmark_2_relfol_ood_180": _strip(b_relfol),
            "benchmark_3_proofwriter_510": _strip(b_pw),
            "cross_phase_mcnemar": cross_mcn,
            "elapsed_s": round(time.perf_counter() - t_all, 1),
        }
        RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
        RESULTS_PATH.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\nSaved verified Phase 16B Dual-Process results to {RESULTS_PATH}", flush=True)


if __name__ == "__main__":
    main()
