"""
Phase 16B — 4-Model Confidence-Gated Multi-Specialist Router (`ebt_jepa/dual_process.py`, ~338M params):

Combines:
  - **System 2 (Formal Neuro-Symbolic VSA Proof Suite, 0 generated tokens):**
      1. `RelationalFOLSpanEncoder` (16.69M, 2-ary FOL + quantifiers + XOR -> Bochner/FHRR DPLL-2)
      2. `ByteSpanVSAEncoder` (16.08M, multi-hop Horn chains -> Soft VSA Cosine-FC)
      3. `WholeStoryFOLEncoder` (155.9M, whole-story cross-sentence coreference -> Bochner/FHRR DPLL-2)
  - **System 1 (Supervised Bidirectional NLI Fallback, 0 generated tokens, ~15 ms/story):**
      `System1NLIClassifier` (`answerdotai/ModernBERT-base`, 149M), a standard 3-class
      supervised NLI classifier trained with cross-entropy; `forward` returns negative
      logits `[-logit_T, -logit_F, -logit_U]` for energy-convention compatibility.
      (`System1LatentEnergy` is kept as a backwards-compatibility alias.)

Epistemic Metacognitive Routing (100% dataset-agnostic, calibrated strictly on `val`):
  System 2 rules whenever it achieves either (a) complete formal parse (`ParseConf >= tau_complete`)
  or (b) a consistent, high-confidence formal VSA proof (`min(e_t, e_f) <= tau_vsa`, clear margin,
  `ParseConf >= tau_proof`). Whenever System 2 reports epistemic parse uncertainty on messy
  nested human prose, the router escalates to the System 1 ModernBERT NLI fallback.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import time
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from .fhrr import FHRRAtomProjector, IntraWordByteJL
from .relational_fol import make_byte_jl_vec_fn, score_relational_fol_vsa
from .relational_slot_encoder import RelationalFOLSpanEncoder, decode_relational_from_outputs
from .slot_encoder import (
    ByteSpanVSAEncoder,
    decode_vector_slots_from_outputs,
    encode_word_bytes_batch,
    solve_vector_episode_zero_llm,
    tokenize_words,
)
from .whole_story_fol_encoder import (
    WholeStoryFOLEncoder,
    _TinyTestBackbone,
    compile_cached_story_predictions,
    extract_story_predictions,
)

ID_TO_LABEL: tuple[str, str, str] = ("True", "False", "Unknown")


def format_premise_conclusion_pair(premises: list[str], conclusion: str) -> tuple[str, str]:
    """Formats `(premises, conclusion)` cleanly for System 1 bidirectional pair encoding."""
    p_txt = " ".join(p.strip() for p in premises if p.strip())
    c_txt = conclusion.strip()
    return p_txt, c_txt


class System1NLIClassifier(nn.Module):
    """
    Standard 3-class supervised bidirectional NLI classifier (`0` generated tokens, `~15 ms/story`).

    Encodes `[CLS] Premises [SEP] Conclusion [SEP]` in a single bidirectional pass, trained
    with standard cross-entropy over `(True, False, Unknown)`. `forward` returns negative logits
    `[-logit_T, -logit_F, -logit_U]` purely for energy-convention compatibility
    (`probs = softmax(-scores)`, lower score = higher class probability).
    """

    def __init__(
        self,
        backbone_name: str = "answerdotai/ModernBERT-base",
        *,
        d_hidden: int = 384,
        dropout: float = 0.2,
    ):
        super().__init__()
        self.backbone_name = backbone_name
        if backbone_name == "tiny_test":
            self.backbone = _TinyTestBackbone(d_model=128)
            d_enc = 128
        else:
            from transformers import AutoModel

            self.backbone = AutoModel.from_pretrained(backbone_name)
            d_enc = int(self.backbone.config.hidden_size)
        self.d_enc = d_enc

        self.pool_attn = nn.Linear(d_enc, 1)
        self.energy_head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(2 * d_enc, d_hidden),
            nn.GELU(),
            nn.LayerNorm(d_hidden),
            nn.Dropout(dropout),
            nn.Linear(d_hidden, 3),
        )

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        """Returns negative class logits `[-logit_T, -logit_F, -logit_U]` `[B, 3]` (lower = higher prob)."""
        out = self.backbone(input_ids=input_ids, attention_mask=attention_mask)
        H = out.last_hidden_state.float()  # [B, T, d_enc]
        h_cls = H[:, 0, :]
        mask_bool = attention_mask.bool()
        attn_logits = self.pool_attn(H).squeeze(-1).masked_fill(~mask_bool, -1e4)
        attn_w = F.softmax(attn_logits, dim=-1).unsqueeze(-1)
        h_pool = (attn_w * H).sum(dim=1)
        # Negate logits `[-logit_T, -logit_F, -logit_U]` for energy-convention compatibility
        return -self.energy_head(torch.cat([h_cls, h_pool], dim=-1))

    @torch.no_grad()
    def predict_single(
        self,
        tokenizer: Any,
        premises: list[str],
        conclusion: str,
        *,
        device: torch.device | str = "cpu",
        max_length: int = 512,
        use_bf16: bool = True,
    ) -> dict[str, Any]:
        p_txt, c_txt = format_premise_conclusion_pair(premises, conclusion)
        enc = tokenizer(
            p_txt,
            c_txt,
            truncation="only_first",
            max_length=max_length,
            return_tensors="pt",
        )
        input_ids = enc["input_ids"].to(device)
        attn_mask = enc["attention_mask"].to(device)
        dev_type = torch.device(device).type
        if use_bf16 and dev_type == "cuda":
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                energies = self(input_ids, attn_mask)[0]
        else:
            energies = self(input_ids, attn_mask)[0]
        probs = F.softmax(-energies.float(), dim=-1)
        top2 = torch.topk(probs, k=2).values
        pred_id = int(energies.argmin().item())
        return {
            "answer": ID_TO_LABEL[pred_id],
            "energies": [round(float(x), 4) for x in energies.tolist()],
            "probs": [round(float(x), 4) for x in probs.tolist()],
            "confidence": round(float(top2[0].item()), 4),
            "margin": round(float((top2[0] - top2[1]).item()), 4),
        }


# Backwards-compatibility alias (checkpoints & external scripts)
System1LatentEnergy = System1NLIClassifier


@dataclass
class DualProcessResult:
    answer: str
    route: str
    system_used: str  # "System2" or "System1"
    parse_conf: float
    s2_energies: tuple[float, float] = (0.0, 0.0)
    s1_probs: list[float] = field(default_factory=list)
    fol_trace: list[str] = field(default_factory=list)
    latency_ms: float = 0.0


@dataclass
class DualProcessThresholds:
    """Epistemic metacognitive routing thresholds (calibrated strictly on validation splits)."""

    # System 2A (`Brick 1 v2` 16.69M 2-ary Relational FOL): weakest-link parse completeness
    tau_rel_complete: float = 0.990
    tau_rel_vsa: float = -8.70
    # System 2B (`Brick 1` 16.08M Horn Cosine-FC): weakest-link completeness + verified Horn proof
    tau_horn_complete: float = 0.995
    tau_horn_conf: float = 0.960
    tau_horn_vsa: float = -9.50
    tau_horn_complete_vsa: float = -9.20
    tau_horn_margin: float = 1.50
    # System 2C (`WholeStoryFOLEncoder` 155.9M Coref FOL): verified whole-story formal proof
    tau_ws_conf: float = 0.920
    tau_ws_vsa: float = -8.70
    tau_ws_margin: float = 1.00
    theta_ws_pred: float = 0.50
    theta_ws_const: float = 0.50


class DualProcessVSACore:
    """
    4-model (~338M param) confidence-gated multi-specialist router
    (`System 2 Formal Encoders -> System 1 ModernBERT NLI Fallback`).

    Zero autoregressive LLM calls, zero generated tokens, zero dataset-specific branches:
    every episode passes through identical epistemic confidence & VSA proof-energy gates.
    """

    def __init__(
        self,
        *,
        system1: System1NLIClassifier | None = None,
        s1_tokenizer: Any = None,
        brick1_rel: RelationalFOLSpanEncoder | None = None,
        brick1_horn: ByteSpanVSAEncoder | None = None,
        whole_story: WholeStoryFOLEncoder | None = None,
        ws_tokenizer: Any = None,
        thresholds: DualProcessThresholds | None = None,
        device: torch.device | str = "cpu",
    ):
        self.system1 = system1
        self.s1_tokenizer = s1_tokenizer
        self.brick1_rel = brick1_rel
        self.brick1_horn = brick1_horn
        self.whole_story = whole_story
        self.ws_tokenizer = ws_tokenizer
        self.thr = thresholds or DualProcessThresholds()
        self.device = torch.device(device)

        self.byte_jl = IntraWordByteJL(d_out=128, seed=2026)
        self.fhrr = FHRRAtomProjector(d_emb=128, d_freq=128, seed=7070)
        self.vec_fn = make_byte_jl_vec_fn(self.byte_jl, device="cpu")

    @torch.no_grad()
    def _eval_s2_rel(self, sents: list[str]) -> tuple[float, str, float, float, list[str], bool]:
        assert self.brick1_rel is not None
        max_words = int(getattr(self.brick1_rel, "max_words", 96))
        max_word_bytes = int(getattr(self.brick1_rel, "max_word_bytes", 22))
        wls = [tokenize_words(s, max_words=max_words) or ["."] for s in sents]
        b_ids, w_mask = encode_word_bytes_batch(wls, max_word_bytes=max_word_bytes, device=self.device)
        out = self.brick1_rel(b_ids, w_mask)
        qc = torch.softmax(out["quant_logits"].float(), dim=-1).max(dim=-1).values.min().item()
        ic = torch.softmax(out["imp_logits"].float(), dim=-1).max(dim=-1).values.min().item()
        rc = torch.softmax(out["slot_role_logits"].float(), dim=-1).max(dim=-1).values.min().item()
        conf = float(min(qc, ic, rc))
        if conf < self.thr.tau_rel_complete:
            return conf, "Unknown", 0.0, 0.0, [], False
        fols = decode_relational_from_outputs(out, wls)
        et, ef, meta = score_relational_fol_vsa(
            fols[:-1], fols[-1], self.fhrr, self.vec_fn, cos_threshold=0.88, contra_cos_threshold=0.98
        )
        incons = bool(meta.get("base_inconsistent"))
        if incons or min(et, ef) > self.thr.tau_rel_vsa:
            ans = "Unknown"
        else:
            ans = "True" if et <= ef else "False"
        return conf, ans, float(et), float(ef), fols, incons

    @torch.no_grad()
    def _eval_s2_horn(self, sents: list[str]) -> tuple[float, float, str, float, float]:
        assert self.brick1_horn is not None
        max_words = int(getattr(self.brick1_horn, "max_words", 72))
        max_word_bytes = int(getattr(self.brick1_horn, "max_word_bytes", 20))
        wls = [tokenize_words(s, max_words=max_words) or ["."] for s in sents]
        b_ids, w_mask = encode_word_bytes_batch(wls, max_word_bytes=max_word_bytes, device=self.device)
        out = self.brick1_horn(b_ids, w_mask)
        pr = torch.sigmoid(out["sent_rule_logits"].float())
        pa = torch.sigmoid(out["slot_active_logits"].float())
        act = pa >= 0.5
        sm_vals = torch.softmax(out["slot_subj_mode_logits"].float(), dim=-1).max(dim=-1).values[act] if act.any() else None

        mean_conf = float(min(
            torch.maximum(pr, 1.0 - pr).mean().item(),
            torch.maximum(pa, 1.0 - pa).mean().item(),
            sm_vals.mean().item() if sm_vals is not None else 0.0,
        ))
        weak_conf = float(min(
            torch.maximum(pr, 1.0 - pr).min().item(),
            torch.maximum(pa, 1.0 - pa).min().item(),
            sm_vals.min().item() if sm_vals is not None else 0.0,
        ))
        if mean_conf < self.thr.tau_horn_conf and weak_conf < self.thr.tau_horn_complete:
            return mean_conf, weak_conf, "Unknown", 0.0, 0.0
        slots = decode_vector_slots_from_outputs(out, wls, self.byte_jl)
        tau_use = self.thr.tau_horn_complete_vsa if weak_conf >= self.thr.tau_horn_complete else self.thr.tau_horn_vsa
        res = solve_vector_episode_zero_llm(slots[:-1], slots[-1], self.byte_jl, self.fhrr, tau=tau_use)
        return mean_conf, weak_conf, str(res["answer"]), float(res["energy_q"]), float(res["energy_not_q"])

    @torch.no_grad()
    def _eval_s2_whole_story(self, sents: list[str]) -> tuple[float, str, float, float, list[str], bool]:
        assert self.whole_story is not None and self.ws_tokenizer is not None
        cached = extract_story_predictions(
            self.whole_story, self.ws_tokenizer, sents, device=self.device, use_bf16=(self.device.type == "cuda")
        )
        conf = float(cached.get("parse_conf", 0.0))
        if conf < self.thr.tau_ws_conf:
            return conf, "Unknown", 0.0, 0.0, [], False
        fols, _ = compile_cached_story_predictions(
            cached, theta_pred=self.thr.theta_ws_pred, theta_const=self.thr.theta_ws_const
        )
        et, ef, meta = score_relational_fol_vsa(
            fols[:-1], fols[-1], self.fhrr, self.vec_fn, cos_threshold=0.88, contra_cos_threshold=0.98
        )
        incons = bool(meta.get("base_inconsistent"))
        if incons or min(et, ef) > self.thr.tau_ws_vsa or abs(et - ef) <= self.thr.tau_ws_margin:
            return conf, "Unknown", float(et), float(ef), fols, incons
        ans = "True" if et < ef else "False"
        return conf, ans, float(et), float(ef), fols, incons

    @torch.no_grad()
    def solve(
        self,
        premises: list[str],
        conclusion: str,
        *,
        mode: str = "dual",  # "dual" | "system2_only" | "system1_only"
    ) -> DualProcessResult:
        """
        Solves one raw natural-language episode with 0 generated tokens.
          - `mode="system1_only"`: pure supervised bidirectional NLI (`System1NLIClassifier`)
          - `mode="system2_only"`: pure Formal VSA suite (abstains to `Unknown` when unproved)
          - `mode="dual"`: System 2 formal proof first -> System 1 NLI fallback on uncertainty
        """
        t0 = time.perf_counter()
        sents = [p.strip() for p in premises if p.strip()] + [conclusion.strip()]

        if mode == "system1_only":
            assert self.system1 is not None and self.s1_tokenizer is not None
            s1 = self.system1.predict_single(
                self.s1_tokenizer, premises, conclusion, device=self.device, use_bf16=(self.device.type == "cuda")
            )
            return DualProcessResult(
                answer=s1["answer"],
                route="S1_LatentEnergy",
                system_used="System1",
                parse_conf=0.0,
                s1_probs=s1["probs"],
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )

        best_conf = 0.0
        best_trace: list[str] = []
        best_e = (0.0, 0.0)

        # System 2A: Complete 2-ary Relational FOL Parse (`Brick 1 v2`)
        if self.brick1_rel is not None:
            c_rel, ans_rel, et, ef, fols, incons = self._eval_s2_rel(sents)
            best_conf = max(best_conf, c_rel)
            if c_rel >= self.thr.tau_rel_complete and not incons:
                return DualProcessResult(
                    answer=ans_rel,
                    route="S2_RelFOL_Complete",
                    system_used="System2",
                    parse_conf=c_rel,
                    s2_energies=(et, ef),
                    fol_trace=fols,
                    latency_ms=(time.perf_counter() - t0) * 1000.0,
                )

        # System 2B: Complete Horn Parse OR Verified Multi-Hop Horn Proof (`Brick 1`)
        if self.brick1_horn is not None:
            c_h, w_h, ans_h, eq, enq = self._eval_s2_horn(sents)
            best_conf = max(best_conf, c_h)
            if w_h >= self.thr.tau_horn_complete:
                return DualProcessResult(
                    answer=ans_h,
                    route="S2_Horn_Complete",
                    system_used="System2",
                    parse_conf=w_h,
                    s2_energies=(eq, enq),
                    latency_ms=(time.perf_counter() - t0) * 1000.0,
                )
            if (
                ans_h != "Unknown"
                and c_h >= self.thr.tau_horn_conf
                and min(eq, enq) <= self.thr.tau_horn_vsa
                and abs(eq - enq) > self.thr.tau_horn_margin
            ):
                return DualProcessResult(
                    answer=ans_h,
                    route="S2_Horn_Proved",
                    system_used="System2",
                    parse_conf=c_h,
                    s2_energies=(eq, enq),
                    latency_ms=(time.perf_counter() - t0) * 1000.0,
                )

        # System 2C: Verified Whole-Story Coreference Proof (`WholeStoryFOLEncoder`)
        if self.whole_story is not None and self.ws_tokenizer is not None:
            c_ws, ans_ws, et, ef, fols, incons = self._eval_s2_whole_story(sents)
            best_conf = max(best_conf, c_ws)
            best_trace = fols
            best_e = (et, ef)
            if ans_ws != "Unknown" and not incons:
                return DualProcessResult(
                    answer=ans_ws,
                    route="S2_WholeStory_Proved",
                    system_used="System2",
                    parse_conf=c_ws,
                    s2_energies=(et, ef),
                    fol_trace=fols,
                    latency_ms=(time.perf_counter() - t0) * 1000.0,
                )

        if mode == "system2_only" or self.system1 is None or self.s1_tokenizer is None:
            return DualProcessResult(
                answer="Unknown",
                route="S2_Abstain_Unknown",
                system_used="System2",
                parse_conf=best_conf,
                s2_energies=best_e,
                fol_trace=best_trace,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
            )

        # System 1 Escalation: Non-AR Latent Energy (`0` generated tokens!)
        s1 = self.system1.predict_single(
            self.s1_tokenizer, premises, conclusion, device=self.device, use_bf16=(self.device.type == "cuda")
        )
        return DualProcessResult(
            answer=s1["answer"],
            route="S1_LatentEnergy_Fallback",
            system_used="System1",
            parse_conf=best_conf,
            s2_energies=best_e,
            s1_probs=s1["probs"],
            fol_trace=best_trace,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
        )
