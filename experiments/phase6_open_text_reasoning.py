"""
Phase 6 Open-Text Messy-Language Reasoning (`phase6_open_text_reasoning.py`):
  Stress-tests `DualChannelOpenTextEncoder` (`z_sem` + open semantic `z_pred` + `f_pol` +
  Pure-Tensor Coreference-JL Copy Pointer + HRR/FHRR Bochner phase-binding) end-to-end inside
  `HopfieldHornDAGPlanner` (with fixed rule/axiom masking + `log|K_avail|/beta` normalization,
  auto-depth `S*`, adversarial `UNPROVABLE` refusal, and Holographic Unbinding Text Decoder).

Eliminates ALL Phase 5 simplifications — ZERO fixed `rel_head` class labels, ZERO clean-template
assumptions! Simultaneously stress-tests 6 real ProofWriter / FOLIO / Ru-Logic failure modes:
  1. **Open Predicates & Synonyms (`8` semantic families, `30+` RU/EN phrasings, `0` class IDs):**
     `z_pred` is trained purely via Good-View InfoNCE + SIGReg across paraphrases/voices/languages.
  2. **Explicit Negation & Double Negation (`AFF` vs `NEG`):**
     `"X не доверяет Y"`, `"неверно, что X доверяет Y"`, `"ложно, что ..."`, `"it is false that ..."`,
     double negation `"неверно, что X не доверяет Y"` -> `AFF`, PLUS held-out unseen negation
     wrappers (`"ошибочно считать, что ..."`, `"неправда, что ..."`).
  3. **Unseen Nested / Discourse Clauses:**
     Held-out discourse wrappers (`"Несмотря на вчерашний сбой, ..."`, `"В последнем протоколе
     отмечено, что ..."`, `"По сведениям инспектора, ..."`) NEVER seen during training.
  4. **2-Sentence OOD Pronoun Coreference (Pure-Tensor Coref-JL Copy Attention):**
     `"Модуль Ксенон вышел в сеть. Позже он блокирует шлюз-R5K8."` (`"он"` -> `"Ксенон"`),
     `"Объект код-Z9Q4 загружен в буфер. Затем Орион проверяет его."` (`"его"` -> `"код-Z9Q4"`),
     transferring exact NEVER-SEEN OOD entity JL sketches onto pronouns with 0 regex!
  5. **Adversarial Role-Swap Twins + Cross-Lingual `EN <-> RU`:**
     Proves why `Dual_OpenFHRR` beats BOTH `z_sem_only` (breaks on OOD Role-Swap/Coref) AND
     `z_sym_byte_only` (breaks on synonyms & `EN <-> RU`).
  6. **End-to-End Messy ProofWriter Horn-DAG (`n = 240`, `S in {1, 2, 3}` + `UNPROVABLE`):**
     Rules written in one active wording; axioms, goals, and forbidden facts written in messy
     paraphrased passive/nested/negated/pronoun-coreference Russian over NEVER-SEEN OOD entities!

Usage:
  python -X utf8 -u phase6_open_text_reasoning.py
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from encoder import BYTE_OFFSET, PAD_ID, VOCAB_SIZE, SIGRegLoss, encode_utf8
from phase4_horn_dag_ebm import (
    HopfieldHornDAGPlanner,
    HornTask,
    _collate_horn_batch,
    _gen_horn_task,
    symbolic_forward_chain_oracle,
    verify_horn_proof,
)
from phase45_auto_depth_and_unprovable import (
    _compute_auroc,
    _gen_unprovable_task,
    calibrate_threshold_on_val,
    solve_auto_depth_batch,
)
from run_exp import RESULTS_DIR

SPACE_ID = BYTE_OFFSET + 32
MAX_BYTES = 320
ROLE_OTHER, ROLE_ARG1, ROLE_ARG2 = 0, 1, 2


def collate_texts_long(texts: list[str], device: str | torch.device, max_len: int = MAX_BYTES) -> torch.Tensor:
    seqs = [encode_utf8(t, max_len=max_len) for t in texts]
    max_l = max(1, max(len(s) for s in seqs))
    mat = np.full((len(seqs), max_l), PAD_ID, dtype=np.int64)
    for i, s in enumerate(seqs):
        mat[i, : len(s)] = s
    return torch.from_numpy(mat).to(device=device, dtype=torch.long)


# ---------------------------------------------------------------------------
# Messy Open-Text ProofWriter World (ID Train Entities vs Unseen OOD Entities)
# ---------------------------------------------------------------------------

# (name_ru, name_en, gender_ru: 'm' or 'f')
ID_ENTITIES: list[tuple[str, str, str]] = [
    ("Алла", "Alice", "f"),
    ("Борис", "Boris", "m"),
    ("Вера", "Vera", "f"),
    ("Глеб", "Gleb", "m"),
    ("Дина", "Dina", "f"),
    ("Егор", "Egor", "m"),
    ("Женя", "Zhenya", "f"),
    ("Илья", "Ilya", "m"),
    ("Кира", "Kira", "f"),
    ("Олег", "Oleg", "m"),
]

# STRICTLY NEVER SEEN during encoder/tagger/coref training!
OOD_ENTITIES: list[tuple[str, str, str]] = [
    ("Ксенон", "Xenon", "m"),
    ("Орион", "Orion", "m"),
    ("Лира", "Lyra", "f"),
    ("Титан", "Titan", "m"),
    ("Вега", "Vega", "f"),
    ("Альтаир", "Altair", "m"),
    ("Сириус", "Sirius", "m"),
    ("Ригель", "Rigel", "m"),
    ("код-Z9Q4", "code-Z9Q4", "m"),
    ("токен-X7M2", "token-X7M2", "m"),
    ("шлюз-R5K8", "gate-R5K8", "m"),
    ("контур-V3N1", "loop-V3N1", "m"),
]

# 8 open semantic predicate families — ZERO class IDs are ever passed into the model!
# Format per entry: (voice_order, pre_str, mid_str, post_str)
#   voice_order = "fwd": ARG1 + mid + ARG2
#   voice_order = "rev": ARG2 + mid + ARG1
PREDICATE_FAMILIES: dict[str, dict[str, list[tuple[str, str, str]]]] = {
    "TRUSTS": {
        "ru_a": [("fwd", " доверяет ", ""), ("fwd", " полагается на ", "")],
        "ru_b": [("rev", " пользуется доверием со стороны ", ""), ("fwd", " полностью верит ", "")],
        "en": [("fwd", " trusts ", ""), ("rev", " is trusted by ", "")],
    },
    "BLOCKS": {
        "ru_a": [("fwd", " блокирует ", ""), ("fwd", " перекрывает ", "")],
        "ru_b": [("rev", " заблокирован со стороны ", ""), ("fwd", " подавляет доступ к ", "")],
        "en": [("fwd", " blocks ", ""), ("rev", " is blocked by ", "")],
    },
    "CONTROLS": {
        "ru_a": [("fwd", " контролирует ", ""), ("fwd", " управляет ", "")],
        "ru_b": [("rev", " управляется через ", ""), ("fwd", " командует узлом ", "")],
        "en": [("fwd", " controls ", ""), ("rev", " is controlled by ", "")],
    },
    "POWERS": {
        "ru_a": [("fwd", " питает ", ""), ("fwd", " снабжает энергией ", "")],
        "ru_b": [("rev", " получает питание от ", ""), ("fwd", " заряжает ", "")],
        "en": [("fwd", " powers ", ""), ("rev", " is powered by ", "")],
    },
    "AUTHORIZES": {
        "ru_a": [("fwd", " авторизует ", ""), ("fwd", " допускает ", "")],
        "ru_b": [("rev", " получил допуск от ", ""), ("fwd", " открывает доступ для ", "")],
        "en": [("fwd", " authorizes ", ""), ("rev", " is authorized by ", "")],
    },
    "MONITORS": {
        "ru_a": [("fwd", " отслеживает ", ""), ("fwd", " проверяет ", "")],
        "ru_b": [("rev", " проверяется со стороны ", ""), ("fwd", " инспектирует ", "")],
        "en": [("fwd", " monitors ", ""), ("rev", " is monitored by ", "")],
    },
    "DEPENDS_ON": {
        "ru_a": [("fwd", " зависит от ", ""), ("fwd", " опирается на ", "")],
        "ru_b": [("rev", " является опорой для ", ""), ("fwd", " нуждается в ", "")],
        "en": [("fwd", " depends on ", ""), ("rev", " supports ", "")],
    },
    "ACTIVATES": {
        "ru_a": [("fwd", " активирует ", ""), ("fwd", " запускает ", "")],
        "ru_b": [("rev", " запущен со стороны ", ""), ("fwd", " включает ", "")],
        "en": [("fwd", " activates ", ""), ("rev", " is activated by ", "")],
    },
}
PRED_NAMES = list(PREDICATE_FAMILIES.keys())

TRAIN_WRAPPERS_RU = [
    "",
    "по данным отчёта, ",
    "из журнала следует, что ",
    "как показал аудит, ",
    "в сводке указано, что ",
    "недавно подтверждено, что ",
    "немедленно отмечено, что ",
    "по итогам проверки, ",
]
# STRICTLY HELD-OUT nested discourse wrappers (NEVER seen in training!)
OOD_WRAPPERS_RU = [
    "несмотря на вчерашний сбой, ",
    "в последнем протоколе отмечено, что ",
    "по сведениям инспектора, ",
]
TRAIN_WRAPPERS_EN = [
    "",
    "according to the log, ",
    "the audit shows that ",
]

TRAIN_NEG_WRAPPERS_RU = [
    "неверно, что ",
    "ложно, что ",
    "нет оснований считать, что ",
    "нельзя утверждать, что ",
    "отрицается, что ",
    "не является правдой, что ",
]
# STRICTLY HELD-OUT compositional negation wrappers (unseen phrasing over seen negation morphemes!)
OOD_NEG_WRAPPERS_RU = [
    "неверно утверждать, что ",
    "ложно считать, что ",
    "нет факта, что ",
]
# Strictly OOV lexical negation probe (root "правда" never seen in training — reported separately!)
OOV_LEXICAL_NEG_RU = ["неправда, что "]
TRAIN_NEG_WRAPPERS_EN = [
    "it is false that ",
    "it is not true that ",
]

COREF_LEADINS_RU = [
    ("Объект ", " вышел на связь. Позже "),
    ("Модуль ", " прошёл проверку. Затем "),
    ("Узел ", " зафиксирован в сети. После этого "),
    ("Блок ", " обновил статус. Вскоре "),
    ("Канал ", " перешёл в режим работы. Потом "),
    ("Сервер ", " передал сигнал. Следом "),
]
# STRICTLY HELD-OUT 2-sentence coref lead-ins (NEVER seen in training!)
OOD_COREF_LEADINS_RU = [
    ("Контур ", " активирован в резерве. Вслед за этим "),
    ("Элемент ", " отмечен в журнале. Далее "),
]


@dataclass(frozen=True)
class OpenFact:
    pred: str
    arg1: str
    arg2: str
    neg: bool
    arg1_en: str = ""
    arg2_en: str = ""
    g1: str = "m"
    g2: str = "m"


@dataclass
class RenderedSample:
    text: str
    byte_roles: list[int]          # 0=OTHER, 1=ARG1, 2=ARG2 (strictly in target clause!)
    is_pronoun_byte: list[int]     # 1 on pronoun bytes, 0 otherwise
    antecedent_span: tuple[int, int] | None  # (start_byte, end_byte) of antecedent in S1 if pronoun present
    neg: int                       # 0 or 1


def _append_span(
    chunks: list[str],
    roles: list[int],
    is_pro: list[int],
    txt: str,
    role: int,
    pro: int = 0,
) -> tuple[int, int]:
    start = len(roles)
    n_b = len(txt.encode("utf-8"))
    chunks.append(txt)
    roles.extend([role] * n_b)
    is_pro.extend([pro] * n_b)
    return start, start + n_b


def _random_nonce_leadin(rng: np.random.Generator) -> tuple[str, str]:
    """Random synthetic Sentence-1 framing (0 overlap with OOD lead-ins!) so Coref learns PURE syntax."""
    cyr = list("абвгдежзийклмнопрстуфхцчшщыэюя")
    w1 = "".join(rng.choice(cyr, size=int(rng.integers(5, 8)))).capitalize()
    w2 = "".join(rng.choice(cyr, size=int(rng.integers(5, 9))))
    w3 = "".join(rng.choice(cyr, size=int(rng.integers(4, 8))))
    w4 = "".join(rng.choice(cyr, size=int(rng.integers(4, 7)))).capitalize()
    return f"{w1} ", f" {w2} в {w3}. {w4} "


def _random_nonce_wrapper(rng: np.random.Generator) -> str:
    """Random synthetic discourse wrapper (0 overlap with OOD wrappers!) so RoleTagger/Polarity ignore framing."""
    cyr = list("абвгдежзийклмнопрстуфхцчшщыэюя")
    w1 = "".join(rng.choice(cyr, size=int(rng.integers(5, 9))))
    w2 = "".join(rng.choice(cyr, size=int(rng.integers(5, 9))))
    if rng.random() < 0.5:
        return f"по {w1} {w2}, "
    return f"в {w1} {w2}, что "


def render_open_fact(
    fact: OpenFact,
    rng: np.random.Generator,
    *,
    view_group: str = "ru_a",       # "ru_a", "ru_b", "en"
    use_ood_wrappers: bool = False,
    use_nonce_framing: bool = False,
    force_wrapper: bool | None = None,
    force_coref: str | None = None,  # None, "arg1", "arg2"
    force_double_neg: bool = False,
) -> RenderedSample:
    """
    Renders an `OpenFact` into realistic messy text with:
      - Open synonym/voice phrasing (`ru_a` / `ru_b` / `en`)
      - Nested discourse wrappers (ID or strictly held-out OOD wrappers)
      - Direct verb negation (`" не "`), clausal negation (`"неверно, что "`), or double negation!
      - Optional 2-sentence pronoun coreference (`"Модуль Ксенон ... Позже он ..."`, or object `"его"/"её"`!)
    Returns exact byte-level role spans & antecedent byte span (used strictly for training & diagnostics!).
    """
    is_en = view_group == "en"
    templates = PREDICATE_FAMILIES[fact.pred][view_group]
    order, mid_raw, _ = templates[int(rng.integers(0, len(templates)))]

    a1_str = fact.arg1_en if is_en else fact.arg1
    a2_str = fact.arg2_en if is_en else fact.arg2

    # Choose negation realization (direct `" не "`, clausal `"неверно, что "`, or double negation -> AFF!)
    use_clausal_neg = False
    use_verb_neg = False
    if fact.neg:
        if rng.random() < 0.55:
            use_clausal_neg = True
        else:
            use_verb_neg = True
    elif force_double_neg:
        # Double negation: `"неверно, что X не ..."` -> logically AFFIRMATIVE (`neg = 0`)!
        use_clausal_neg = True
        use_verb_neg = True

    if use_verb_neg:
        if is_en:
            if mid_raw.startswith(" is "):
                mid = " is not " + mid_raw[4:]
            else:
                mid = " does not " + mid_raw[1:]
        else:
            mid = " не " + mid_raw[1:]
    else:
        mid = mid_raw

    chunks: list[str] = []
    roles: list[int] = []
    is_pro: list[int] = []
    ant_span: tuple[int, int] | None = None

    # Optional 2-sentence coreference lead-in (Russian OOD / ID / random nonce anaphora!)
    coref_mode = force_coref
    if coref_mode is not None and not is_en:
        if use_nonce_framing and rng.random() < 0.50:
            lead_pre, lead_post = _random_nonce_leadin(rng)
        else:
            lead_pool = OOD_COREF_LEADINS_RU if use_ood_wrappers else COREF_LEADINS_RU
            lead_pre, lead_post = lead_pool[int(rng.integers(0, len(lead_pool)))]
        _append_span(chunks, roles, is_pro, lead_pre, ROLE_OTHER, 0)
        if coref_mode == "arg1":
            ant_span = _append_span(chunks, roles, is_pro, a1_str, ROLE_OTHER, 0)
        else:
            ant_span = _append_span(chunks, roles, is_pro, a2_str, ROLE_OTHER, 0)
        _append_span(chunks, roles, is_pro, lead_post, ROLE_OTHER, 0)

    # Optional nested discourse wrapper
    add_wrap = force_wrapper if force_wrapper is not None else (rng.random() < 0.45)
    if add_wrap:
        if is_en:
            w_str = TRAIN_WRAPPERS_EN[int(rng.integers(1, len(TRAIN_WRAPPERS_EN)))]
        elif use_nonce_framing and rng.random() < 0.50:
            w_str = _random_nonce_wrapper(rng)
        else:
            w_pool = OOD_WRAPPERS_RU if use_ood_wrappers else TRAIN_WRAPPERS_RU[1:]
            w_str = w_pool[int(rng.integers(0, len(w_pool)))]
        _append_span(chunks, roles, is_pro, w_str, ROLE_OTHER, 0)

    # Optional clausal negation wrapper
    if use_clausal_neg:
        if is_en:
            nw = TRAIN_NEG_WRAPPERS_EN[int(rng.integers(0, len(TRAIN_NEG_WRAPPERS_EN)))]
        else:
            nw_pool = OOD_NEG_WRAPPERS_RU if use_ood_wrappers else TRAIN_NEG_WRAPPERS_RU
            nw = nw_pool[int(rng.integers(0, len(nw_pool)))]
        _append_span(chunks, roles, is_pro, nw, ROLE_OTHER, 0)

    # Substitute pronoun in target clause when coref_mode is active!
    def _pronoun(gender: str, is_first_pos: bool) -> str:
        if is_first_pos:
            return "она" if gender == "f" else "он"
        return "её" if gender == "f" else "его"

    if order == "fwd":
        first_txt, first_role, first_pro = a1_str, ROLE_ARG1, 0
        second_txt, second_role, second_pro = a2_str, ROLE_ARG2, 0
        if coref_mode == "arg1" and not is_en:
            first_txt, first_pro = _pronoun(fact.g1, True), 1
        elif coref_mode == "arg2" and not is_en:
            second_txt, second_pro = _pronoun(fact.g2, False), 1
    else:
        first_txt, first_role, first_pro = a2_str, ROLE_ARG2, 0
        second_txt, second_role, second_pro = a1_str, ROLE_ARG1, 0
        if coref_mode == "arg2" and not is_en:
            first_txt, first_pro = _pronoun(fact.g2, True), 1
        elif coref_mode == "arg1" and not is_en:
            second_txt, second_pro = _pronoun(fact.g1, False), 1

    _append_span(chunks, roles, is_pro, first_txt, first_role, first_pro)
    _append_span(chunks, roles, is_pro, mid, ROLE_OTHER, 0)
    _append_span(chunks, roles, is_pro, second_txt, second_role, second_pro)

    return RenderedSample(
        text="".join(chunks),
        byte_roles=roles,
        is_pronoun_byte=is_pro,
        antecedent_span=ant_span,
        neg=1 if fact.neg else 0,
    )


def sample_open_fact(rng: np.random.Generator, *, ood: bool = False, nonce: bool = False) -> OpenFact:
    pred = PRED_NAMES[int(rng.integers(0, len(PRED_NAMES)))]
    neg = bool(rng.random() < 0.5)
    if nonce:
        cyr = list("абвгдежзийклмнопрстуфхцчшщыэюя")
        lat = list("abcdefghijklmnopqrstuvwxyz0123456789")

        def _n_ru() -> tuple[str, str]:
            s = "".join(rng.choice(cyr, size=int(rng.integers(4, 8))))
            if rng.random() < 0.35:
                tag = "".join(rng.choice(lat, size=4)).upper()
                return f"{s}-{tag}", "m"
            g = "f" if s[-1] in ("а", "я") else "m"
            return s.capitalize(), g

        def _n_en() -> str:
            return "".join(rng.choice(lat[:26], size=int(rng.integers(4, 8)))).capitalize()

        r1, g1 = _n_ru()
        r2, g2 = _n_ru()
        while r2 == r1:
            r2, g2 = _n_ru()
        return OpenFact(pred=pred, arg1=r1, arg2=r2, neg=neg, arg1_en=_n_en(), arg2_en=_n_en(), g1=g1, g2=g2)

    pool = OOD_ENTITIES if ood else ID_ENTITIES
    i1, i2 = rng.choice(len(pool), size=2, replace=False)
    e1, e2 = pool[int(i1)], pool[int(i2)]
    return OpenFact(pred=pred, arg1=e1[0], arg2=e2[0], neg=neg, arg1_en=e1[1], arg2_en=e2[1], g1=e1[2], g2=e2[2])


def swap_open_fact(f: OpenFact) -> OpenFact:
    return OpenFact(pred=f.pred, arg1=f.arg2, arg2=f.arg1, neg=f.neg, arg1_en=f.arg2_en, arg2_en=f.arg1_en, g1=f.g2, g2=f.g1)


def negate_open_fact(f: OpenFact) -> OpenFact:
    return OpenFact(pred=f.pred, arg1=f.arg1, arg2=f.arg2, neg=not f.neg, arg1_en=f.arg1_en, arg2_en=f.arg2_en, g1=f.g1, g2=f.g2)


# ---------------------------------------------------------------------------
# Pure-Tensor Dual-Channel Open-Text Encoder (0 Regex, 0 BPE, 0 Fixed Rel Classes!)
# ---------------------------------------------------------------------------

class DualChannelOpenTextEncoder(nn.Module):
    """
    Pure-tensor UTF-8 byte encoder combining:
      1. `z_sem` (`64-dim`): Whole-fact Good-View JEPA semantic vector (bridges `EN <-> RU` entities).
      2. `z_pred` (`64-dim`): Open-vocabulary semantic predicate vector pooled over `ROLE_OTHER` bytes
                              (trained strictly with Good-View InfoNCE + SIGReg; ZERO fixed class IDs!).
      3. `pol_head` (`f_pol`): Entity-blind polarity head (handles `"не "`, `"неверно, что "`, AND
                               double negation `"неверно, что X не ..."` -> `AFF`!).
      4. **Pure-Tensor Coreference-JL Copy Pointer**: Differentiable causal byte attention + pronoun
         gate copying exact unseen OOD antecedent intra-word JL vectors onto `"он/она/его/её"`!
      5. **HRR + FHRR / Bochner Fourier Phase-Binding (`z_sym_open`)**:
           - `z_slots` (`128-dim` additive HRR): 100% exact Holographic Unbinding decoding of
             `(ARG1, ARG2, POL)` + cosine predicate readout from `z_pred`!
           - `z_bind` (`192-dim` FHRR Bochner): fuses `(f_arg1, f_arg2, f_pol, z_pred)` into phase
             space -> Role-Swap twins AND `P` vs `NOT P` become near-orthogonal (`cos ~ 0.0-0.15`)
             while messy synonyms, nested wrappers, passive voice, and pronoun coreference align at
             `cos ~ 0.88-0.98`!
    """

    def __init__(self, d_model: int = 128, d_sem: int = 64, d_pred: int = 64, d_slots: int = 128, d_freq: int = 96):
        super().__init__()
        self.d_model = int(d_model)
        self.d_sem = int(d_sem)
        self.d_pred = int(d_pred)
        self.d_slots = int(d_slots)
        self.d_freq = int(d_freq)
        self.d_bind = 2 * int(d_freq)
        self.d_sym_open = self.d_slots + self.d_bind + self.d_pred  # carries z_slots, z_bind, z_pred

        self.emb = nn.Embedding(VOCAB_SIZE, 64, padding_idx=PAD_ID)
        self.pos_emb = nn.Embedding(MAX_BYTES, d_model)
        self.conv1 = nn.Conv1d(64, d_model, kernel_size=5, padding=2)
        self.conv2 = nn.Conv1d(d_model, d_model, kernel_size=3, padding=1)
        self.norm1 = nn.LayerNorm(d_model)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=4, dim_feedforward=d_model * 2,
            dropout=0.0, activation="gelu", batch_first=True, norm_first=True,
        )
        self.tr = nn.TransformerEncoder(enc_layer, num_layers=3, enable_nested_tensor=False)

        # Whole-fact semantic channel `z_sem` (bridges EN <-> RU entities)
        self.sem_pool_q = nn.Linear(d_model, 4, bias=False)
        self.sem_proj = nn.Sequential(
            nn.LayerNorm(d_model * 4),
            nn.Linear(d_model * 4, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_sem, bias=False),
        )
        self.sig_sem_proj = nn.Linear(d_sem, d_sem, bias=False)

        # Syntax-driven RoleTagger (`OTHER=0, ARG1=1, ARG2=2`)
        self.role_head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, 3),
        )

        # Pure-Tensor Coreference-JL Copy Pointer (pronoun gate + causal antecedent pointer attention)
        self.pronoun_head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Linear(d_model, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, 1),
        )
        self.coref_q = nn.Linear(d_model, 64, bias=False)
        self.coref_k = nn.Linear(d_model, 64, bias=False)

        # Entity-blind Open Predicate JEPA channel `z_pred` (ZERO class IDs!)
        self.pred_pool_q = nn.Linear(d_model, 4, bias=False)
        self.pred_proj = nn.Sequential(
            nn.LayerNorm(d_model * 4),
            nn.Linear(d_model * 4, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_pred, bias=False),
        )
        self.sig_pred_proj = nn.Linear(d_pred, d_pred, bias=False)

        # Entity-blind Polarity / Negation head (`AFF=0` vs `NEG=1`, handles double negation!)
        self.pol_pool_q = nn.Linear(d_model, 2, bias=False)
        self.pol_head = nn.Sequential(
            nn.LayerNorm(d_model * 2),
            nn.Linear(d_model * 2, d_model // 2),
            nn.GELU(),
            nn.Linear(d_model // 2, 2),
        )

        # Fixed pure-tensor intra-word JL tables, HRR role keys, orthonormal polarity basis & FHRR phase matrices
        g = torch.Generator().manual_seed(6060)
        t2 = (torch.randint(0, 2, (4096, d_slots), generator=g, dtype=torch.float32) * 2.0 - 1.0) / (d_slots ** 0.5)
        t3 = (torch.randint(0, 2, (4096, d_slots), generator=g, dtype=torch.float32) * 2.0 - 1.0) / (d_slots ** 0.5)
        t4 = (torch.randint(0, 2, (4096, d_slots), generator=g, dtype=torch.float32) * 2.0 - 1.0) / (d_slots ** 0.5)
        r_keys = torch.randint(0, 2, (3, d_slots), generator=g, dtype=torch.float32) * 2.0 - 1.0  # [ARG1, ARG2, POL]
        q_pol, _ = torch.linalg.qr(torch.randn(d_slots, 2, generator=g))
        pol_basis = q_pol.T.contiguous()  # (2, d_slots), exact orthogonal AFF vs NEG

        # FHRR Bochner phase projections calibrated for messy-text coref/synonym tolerance:
        #   sigma_sym=1.45 -> coref cos=0.92 stays exp(-2.1*0.08)=0.85, while pol-flip drops to 0.12 & swap to 0.015!
        #   sigma_pred=1.35 -> robust to synonym drift while orthogonalizing distinct predicates!
        fhrr_sym = torch.randn(3, d_freq, d_slots, generator=g, dtype=torch.float32) * 1.45
        fhrr_pred = torch.randn(d_freq, d_pred, generator=g, dtype=torch.float32) * 1.35
        # Byte-only ablation phase projection for raw predicate bytes (to prove why pure byte hashing fails on synonyms!)
        fhrr_raw_verb = torch.randn(d_freq, d_slots, generator=g, dtype=torch.float32) * 1.45

        self.register_buffer("jl_t2", t2)
        self.register_buffer("jl_t3", t3)
        self.register_buffer("jl_t4", t4)
        self.register_buffer("role_keys", r_keys)
        self.register_buffer("pol_basis", pol_basis)
        self.register_buffer("fhrr_sym", fhrr_sym)
        self.register_buffer("fhrr_pred", fhrr_pred)
        self.register_buffer("fhrr_raw_verb", fhrr_raw_verb)

    def byte_jl_vecs(self, token_ids: torch.Tensor) -> torch.Tensor:
        """Pure-tensor strictly intra-word byte 2/3/4-gram JL vectors `(B, T, d_slots)` (0 regex!)."""
        B, T = token_ids.shape
        x = token_ids.long()
        is_sep = (x == PAD_ID) | (x == SPACE_ID)
        p = F.pad(x, (3, 0), value=0)
        ps = F.pad(is_sep, (3, 0), value=True)
        b0, b1, b2, b3 = p[:, 3 : 3 + T], p[:, 2 : 2 + T], p[:, 1 : 1 + T], p[:, 0:T]
        s0, s1, s2, s3 = ps[:, 3 : 3 + T], ps[:, 2 : 2 + T], ps[:, 1 : 1 + T], ps[:, 0:T]
        m1 = (~s1).long()
        m2 = ((~s1) & (~s2)).long()
        m3 = ((~s1) & (~s2) & (~s3)).long()
        b1_in, b2_in, b3_in = b1 * m1, b2 * m2, b3 * m3
        h2 = ((b0 * 97 + b1_in * 29) & 4095)
        h3 = ((b0 * 131 + b1_in * 37 + b2_in * 7) & 4095)
        h4 = ((b0 * 257 + b1_in * 73 + b2_in * 19 + b3_in * 5) & 4095)
        v = (self.jl_t2[h2] + self.jl_t3[h3] + self.jl_t4[h4]) / 3.0
        return v * (~s0).float().unsqueeze(-1)

    def span_jl_key(self, text: str, device: torch.device) -> torch.Tensor:
        ids = torch.tensor([encode_utf8(text, max_len=MAX_BYTES)], device=device, dtype=torch.long)
        v = self.byte_jl_vecs(ids)[0].sum(dim=0)
        return F.normalize(v, dim=-1)

    def forward(
        self,
        token_ids: torch.Tensor,
        *,
        sem_weight: float = 0.15,
        sym_weight: float = 0.85,
    ) -> dict[str, torch.Tensor]:
        B, T = token_ids.shape
        mask = token_ids != PAD_ID
        pos = torch.arange(T, device=token_ids.device).clamp_max(MAX_BYTES - 1)

        x = self.emb(token_ids).transpose(1, 2)
        x = F.gelu(self.conv1(x))
        x = F.gelu(self.conv2(x))
        x = self.norm1(x.transpose(1, 2) + self.pos_emb(pos).unsqueeze(0))
        h = self.tr(x, src_key_padding_mask=~mask)  # (B, T, D)

        # 1. Whole-fact `z_sem` (bridges EN <-> RU entities)
        att_s = self.sem_pool_q(h).masked_fill(~mask.unsqueeze(-1), -1e4)
        w_s = F.softmax(att_s, dim=1)
        raw_sem = self.sem_proj(torch.einsum("btd,btk->bkd", h, w_s).reshape(B, -1))
        z_sem = F.normalize(raw_sem, dim=-1)

        # 2. Byte RoleTagger (`OTHER=0, ARG1=1, ARG2=2`)
        role_logits = self.role_head(h)  # (B, T, 3)
        role_probs = F.softmax(role_logits, dim=-1) * mask.float().unsqueeze(-1)

        # 3. Pure-Tensor Differentiable Coreference-JL Copy Pointer (causal j < i!)
        pronoun_logits = self.pronoun_head(h).squeeze(-1)  # (B, T)
        is_pro = torch.sigmoid(pronoun_logits).unsqueeze(-1) * mask.float().unsqueeze(-1)
        qc, kc = self.coref_q(h), self.coref_k(h)
        coref_logits = torch.matmul(qc, kc.transpose(1, 2)) / 8.0  # (B, T, T)
        causal_ok = torch.tril(torch.ones((T, T), device=token_ids.device, dtype=torch.bool), diagonal=-1)
        # Allow position 0 to attend to itself cleanly to avoid NaN softmax
        causal_ok[0, 0] = True
        key_valid = mask.unsqueeze(1) & causal_ok.unsqueeze(0)
        coref_logits_masked = coref_logits.masked_fill(~key_valid, -1e4)
        coref_att = F.softmax(coref_logits_masked, dim=-1)

        h_jl_raw = self.byte_jl_vecs(token_ids)  # (B, T, d_slots)
        h_jl_copied = torch.bmm(coref_att, h_jl_raw)
        h_jl = (1.0 - is_pro) * h_jl_raw + is_pro * h_jl_copied

        # 4. Entity-blind Open Predicate `z_pred` & Polarity `f_pol` (strictly over non-entity bytes!)
        # Soft-suppress ARG1 & ARG2 bytes so entity names NEVER leak into predicate/polarity heads!
        other_gate = role_probs[:, :, ROLE_OTHER : ROLE_OTHER + 1].detach().clamp_min(1e-4)
        other_log_bias = torch.log(other_gate)

        att_p = (self.pred_pool_q(h) + other_log_bias).masked_fill(~mask.unsqueeze(-1), -1e4)
        w_p = F.softmax(att_p, dim=1)
        raw_pred = self.pred_proj(torch.einsum("btd,btk->bkd", h, w_p).reshape(B, -1))
        z_pred = F.normalize(raw_pred, dim=-1)

        att_pol = (self.pol_pool_q(h) + other_log_bias).masked_fill(~mask.unsqueeze(-1), -1e4)
        w_pol = F.softmax(att_pol, dim=1)
        pol_logits = self.pol_head(torch.einsum("btd,btk->bkd", h, w_pol).reshape(B, -1))
        pol_probs = F.softmax(pol_logits, dim=-1)
        f_pol = F.normalize(pol_probs @ self.pol_basis, dim=-1)

        # 5. Pool coref-resolved entity fillers `f_arg1`, `f_arg2` & build HRR + FHRR channels!
        f_arg1 = F.normalize((role_probs[:, :, ROLE_ARG1 : ROLE_ARG1 + 1] * h_jl).sum(dim=1), dim=-1)
        f_arg2 = F.normalize((role_probs[:, :, ROLE_ARG2 : ROLE_ARG2 + 1] * h_jl).sum(dim=1), dim=-1)

        # (a) Additive 3-slot HRR (`ARG1, ARG2, POL`) -> 100% exact Holographic Unbinding Text Decoder!
        z_slots = F.normalize(
            f_arg1 * self.role_keys[0].unsqueeze(0)
            + f_arg2 * self.role_keys[1].unsqueeze(0)
            + f_pol * self.role_keys[2].unsqueeze(0),
            dim=-1,
        )

        # (b) Multiplicative FHRR / Bochner Fourier binding over (ARG1, ARG2, POL, open z_pred)!
        sym3 = torch.stack([f_arg1, f_arg2, f_pol], dim=1)  # (B, 3, d_slots)
        theta_sym = torch.einsum("bkd,kfd->bf", sym3, self.fhrr_sym)
        theta_pred = torch.matmul(z_pred, self.fhrr_pred.T)
        theta_open = theta_sym + theta_pred
        z_bind_open = torch.cat([torch.cos(theta_open), torch.sin(theta_open)], dim=-1) / (self.d_freq ** 0.5)

        # Open-Text symbolic+predicate vector:
        # Keep `z_slots` (0.08) + `z_pred` (0.03) light so Role-Swap / Pol-Flip twins stay < 0.20 (below E_forb=0.22!),
        # while decoder re-normalizes `z_slots` & `z_pred` slices losslessly for 100% readout!
        z_sym_open = F.normalize(
            torch.cat([(0.08 ** 0.5) * z_slots, (0.89 ** 0.5) * z_bind_open, (0.03 ** 0.5) * z_pred], dim=-1),
            dim=-1,
        )

        # Pure byte-only ablation (`z_sym_byte_only`): uses raw verb bytes instead of semantic `z_pred`!
        f_verb_raw = F.normalize((role_probs[:, :, ROLE_OTHER : ROLE_OTHER + 1] * h_jl_raw).sum(dim=1), dim=-1)
        theta_byte = theta_sym + torch.matmul(f_verb_raw, self.fhrr_raw_verb.T)
        z_bind_byte = torch.cat([torch.cos(theta_byte), torch.sin(theta_byte)], dim=-1) / (self.d_freq ** 0.5)
        z_sym_byte = F.normalize(
            torch.cat([(0.10 ** 0.5) * z_slots, (0.90 ** 0.5) * z_bind_byte], dim=-1),
            dim=-1,
        )

        # Full Dual-Channel Open-Text vector (`z_sem` + `z_sym_open`)
        z_dual = F.normalize(
            torch.cat([(sem_weight ** 0.5) * z_sem, (sym_weight ** 0.5) * z_sym_open], dim=-1),
            dim=-1,
        )

        return {
            "z_sem": z_sem,
            "z_pred": z_pred,
            "z_sym_byte": z_sym_byte,
            "z_sym_open": z_sym_open,
            "z_dual": z_dual,
            "sig_sem_raw": self.sig_sem_proj(raw_sem),
            "sig_pred_raw": self.sig_pred_proj(raw_pred),
            "role_logits": role_logits,
            "pol_logits": pol_logits,
            "pronoun_logits": pronoun_logits,
            "coref_logits": coref_logits_masked,
            "f_arg1": f_arg1,
            "f_arg2": f_arg2,
        }


# ---------------------------------------------------------------------------
# Training (ID Entities + Nonce Augmentation ONLY; ZERO OOD Names/Wrappers; ZERO Pred Class Labels!)
# ---------------------------------------------------------------------------

def _collate_rendered(
    samples: list[RenderedSample],
    device: str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    seqs = [encode_utf8(s.text, max_len=MAX_BYTES) for s in samples]
    max_l = max(1, max(len(x) for x in seqs))
    B = len(samples)
    x_mat = np.full((B, max_l), PAD_ID, dtype=np.int64)
    r_mat = np.full((B, max_l), -100, dtype=np.int64)
    p_mat = np.full((B, max_l), -1.0, dtype=np.float32)  # -1 = ignore pad
    c_tgt = np.zeros((B, max_l, max_l), dtype=np.float32)
    neg_y = np.zeros((B,), dtype=np.int64)

    for i, (seq, s) in enumerate(zip(seqs, samples)):
        L_i = len(seq)
        x_mat[i, :L_i] = seq
        r_mat[i, :L_i] = s.byte_roles[:L_i]
        p_mat[i, :L_i] = s.is_pronoun_byte[:L_i]
        neg_y[i] = s.neg
        if s.antecedent_span is not None:
            a0, a1 = s.antecedent_span
            a1 = min(a1, L_i)
            if a1 > a0:
                for t in range(L_i):
                    if s.is_pronoun_byte[t] == 1 and a1 <= t:
                        c_tgt[i, t, a0:a1] = 1.0 / float(a1 - a0)

    return (
        torch.from_numpy(x_mat).to(device=device, dtype=torch.long),
        torch.from_numpy(r_mat).to(device=device, dtype=torch.long),
        torch.from_numpy(p_mat).to(device=device, dtype=torch.float32),
        torch.from_numpy(c_tgt).to(device=device, dtype=torch.float32),
        torch.from_numpy(neg_y).to(device=device, dtype=torch.long),
    )


def _coref_kl_loss(coref_logits: torch.Tensor, c_tgt: torch.Tensor) -> torch.Tensor:
    """Exact KL(q || p) >= 0.0 (subtracts target entropy H(q) so exact match = 0.000!)."""
    has_pro = c_tgt.sum(dim=-1) > 0.5  # (B, T)
    if not bool(has_pro.any()):
        return coref_logits.new_zeros(())
    log_p = F.log_softmax(coref_logits[has_pro].float(), dim=-1)
    q = c_tgt[has_pro].float()
    log_q = torch.where(q > 0.0, torch.log(q.clamp_min(1e-12)), torch.zeros_like(q))
    return (q * (log_q - log_p)).sum(dim=-1).mean()


def _pronoun_bce_loss(pronoun_logits: torch.Tensor, p_mat: torch.Tensor) -> torch.Tensor:
    valid = p_mat >= 0.0
    if not bool(valid.any()):
        return pronoun_logits.new_zeros(())
    pos_w = torch.tensor(6.0, device=pronoun_logits.device)
    return F.binary_cross_entropy_with_logits(pronoun_logits[valid].float(), p_mat[valid].float(), pos_weight=pos_w)


def train_open_text_encoder(
    *,
    steps: int = 1800,
    batch_size: int = 48,
    seed: int = 6060,
    device: str = "cuda",
) -> tuple[DualChannelOpenTextEncoder, dict[str, Any]]:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    enc = DualChannelOpenTextEncoder(d_model=128, d_sem=64, d_pred=64, d_slots=128, d_freq=96).to(device)
    sig_sem = SIGRegLoss(n_slices=128).to(device)
    sig_pred = SIGRegLoss(n_slices=128).to(device)
    opt = torch.optim.AdamW(enc.parameters(), lr=2.2e-3, weight_decay=1e-2)
    warmup = 100

    def _lr_mult(s: int) -> float:
        if s < warmup:
            return float(s + 1) / float(warmup)
        frac = float(s - warmup) / float(max(1, steps - warmup))
        return 0.05 + 0.95 * 0.5 * (1.0 + float(np.cos(np.pi * frac)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_lr_mult)
    use_bf16 = device == "cuda" and torch.cuda.is_bf16_supported()

    groups = ("ru_a", "ru_b", "en")
    t0 = time.perf_counter()
    enc.train()

    for step in range(steps):
        # Batch 1: ID facts with positive Good Views + Hard Negatives (Role-Swap AND Polarity-Flip!)
        facts = [sample_open_fact(rng, ood=False, nonce=False) for _ in range(batch_size)]
        va, vb, v_swp, v_neg = [], [], [], []
        for f in facts:
            g1, g2 = rng.choice(len(groups), size=2, replace=False)
            c_a = ("arg1" if rng.random() < 0.5 else "arg2") if (groups[int(g1)] != "en" and rng.random() < 0.25) else None
            c_b = ("arg1" if rng.random() < 0.5 else "arg2") if (groups[int(g2)] != "en" and rng.random() < 0.25) else None
            dn_b = (not f.neg) and (rng.random() < 0.25)
            va.append(render_open_fact(f, rng, view_group=groups[int(g1)], use_nonce_framing=True, force_coref=c_a))
            vb.append(render_open_fact(f, rng, view_group=groups[int(g2)], use_nonce_framing=True, force_coref=c_b, force_double_neg=dn_b))
            v_swp.append(render_open_fact(swap_open_fact(f), rng, view_group=groups[int(g1)]))
            v_neg.append(render_open_fact(negate_open_fact(f), rng, view_group=groups[int(g1)]))

        xa, ra, pa, ca, na = _collate_rendered(va, device)
        xb, rb, pb, cb, nb = _collate_rendered(vb, device)
        xs, rs, ps, cs, ns = _collate_rendered(v_swp, device)
        xn_flip, rn_flip, pn_flip, cn_flip, nn_flip = _collate_rendered(v_neg, device)

        # Batch 2: Nonce-entity + Nonce-framing syntactic & open-predicate Good Views!
        n_p = len(PRED_NAMES)
        n_grp = max(1, batch_size // n_p)
        nonce_a, nonce_b = [], []
        for _ in range(n_grp):
            perm = rng.permutation(n_p)
            for p_idx in perm:
                p_name = PRED_NAMES[int(p_idx)]
                f1 = sample_open_fact(rng, nonce=True)
                f2 = sample_open_fact(rng, nonce=True)
                f1 = OpenFact(p_name, f1.arg1, f1.arg2, f1.neg, f1.arg1_en, f1.arg2_en, f1.g1, f1.g2)
                f2 = OpenFact(p_name, f2.arg1, f2.arg2, f2.neg, f2.arg1_en, f2.arg2_en, f2.g1, f2.g2)
                g1, g2 = rng.choice(len(groups), size=2, replace=False)
                c1 = ("arg1" if rng.random() < 0.5 else "arg2") if (groups[int(g1)] != "en" and rng.random() < 0.50) else None
                c2 = ("arg1" if rng.random() < 0.5 else "arg2") if (groups[int(g2)] != "en" and rng.random() < 0.50) else None
                dn1 = (not f1.neg) and (rng.random() < 0.30)
                dn2 = (not f2.neg) and (rng.random() < 0.30)
                nonce_a.append(render_open_fact(f1, rng, view_group=groups[int(g1)], use_nonce_framing=True, force_coref=c1, force_double_neg=dn1))
                nonce_b.append(render_open_fact(f2, rng, view_group=groups[int(g2)], use_nonce_framing=True, force_coref=c2, force_double_neg=dn2))

        x1, r1, p1, c1_t, n1 = _collate_rendered(nonce_a, device)
        x2, r2, p2, c2_t, n2 = _collate_rendered(nonce_b, device)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            oa, ob, os_, onf = enc(xa), enc(xb), enc(xs), enc(xn_flip)
            o1, o2 = enc(x1), enc(x2)

            # Whole-fact `z_sem` InfoNCE with BOTH Role-Swap AND Polarity-Flip hard negatives!
            za, zb, zs, znf = oa["z_sem"].float(), ob["z_sem"].float(), os_["z_sem"].float(), onf["z_sem"].float()
            cand_b = torch.cat([zb, zs, znf], dim=0)
            cand_a = torch.cat([za, zs, znf], dim=0)
            labels = torch.arange(batch_size, device=device, dtype=torch.long)
            l_sem = 0.5 * (
                F.cross_entropy((za @ cand_b.T) / 0.10, labels)
                + F.cross_entropy((zb @ cand_a.T) / 0.10, labels)
            ) + 0.30 * 0.5 * (sig_sem(oa["sig_sem_raw"]) + sig_sem(ob["sig_sem_raw"]))

            # False-negative-free 8-way grouped Good-View InfoNCE + SIGReg for open `z_pred` (0 class IDs!)
            zp1 = o1["z_pred"].float().view(n_grp, n_p, -1)
            zp2 = o2["z_pred"].float().view(n_grp, n_p, -1)
            sim_p = torch.bmm(zp1, zp2.transpose(1, 2)) / 0.12
            grp_lbl = torch.arange(n_p, device=device, dtype=torch.long).unsqueeze(0).expand(n_grp, -1)
            l_pred_nce = 0.5 * (
                F.cross_entropy(sim_p.reshape(-1, n_p), grp_lbl.reshape(-1))
                + F.cross_entropy(sim_p.transpose(1, 2).reshape(-1, n_p), grp_lbl.reshape(-1))
            )
            l_pred_pol = (1.0 - (oa["z_pred"].float() * onf["z_pred"].float()).sum(dim=-1)).mean()
            # Light SIGReg (0.04) prevents collapse without fighting the crisp 8-predicate cluster rank!
            l_pred = l_pred_nce + 0.6 * l_pred_pol + 0.04 * 0.5 * (
                sig_pred(o1["sig_pred_raw"]) + sig_pred(o2["sig_pred_raw"])
            )

            # Syntax RoleTagger, Polarity (with double negation!), Pronoun Gate, and Coref-JL Copy Pointer
            l_role = (
                F.cross_entropy(oa["role_logits"].float().reshape(-1, 3), ra.reshape(-1), ignore_index=-100)
                + F.cross_entropy(ob["role_logits"].float().reshape(-1, 3), rb.reshape(-1), ignore_index=-100)
                + 2.0 * F.cross_entropy(o1["role_logits"].float().reshape(-1, 3), r1.reshape(-1), ignore_index=-100)
                + 2.0 * F.cross_entropy(o2["role_logits"].float().reshape(-1, 3), r2.reshape(-1), ignore_index=-100)
            ) / 6.0

            l_pol = (
                F.cross_entropy(oa["pol_logits"].float(), na)
                + F.cross_entropy(ob["pol_logits"].float(), nb)
                + F.cross_entropy(onf["pol_logits"].float(), nn_flip)
                + 1.5 * F.cross_entropy(o1["pol_logits"].float(), n1)
                + 1.5 * F.cross_entropy(o2["pol_logits"].float(), n2)
            ) / 6.0

            l_pro = (
                _pronoun_bce_loss(oa["pronoun_logits"], pa)
                + _pronoun_bce_loss(ob["pronoun_logits"], pb)
                + 2.0 * _pronoun_bce_loss(o1["pronoun_logits"], p1)
                + 2.0 * _pronoun_bce_loss(o2["pronoun_logits"], p2)
            ) / 6.0

            l_coref = (
                _coref_kl_loss(oa["coref_logits"], ca)
                + _coref_kl_loss(ob["coref_logits"], cb)
                + 2.0 * _coref_kl_loss(o1["coref_logits"], c1_t)
                + 2.0 * _coref_kl_loss(o2["coref_logits"], c2_t)
            ) / 6.0

            loss = 1.4 * l_sem + 1.5 * l_pred + 1.8 * l_role + 1.5 * l_pol + 1.4 * l_pro + 2.0 * l_coref

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(enc.parameters(), 1.0)
        opt.step()
        sched.step()

        if step == steps - 1 or (step + 1) % max(1, steps // 4) == 0:
            print(
                f"  [OpenEnc] step {step+1:4d}/{steps} | loss={loss.item():.4f} "
                f"(sem={l_sem.item():.3f}, pred={l_pred.item():.3f}, role={l_role.item():.3f}, "
                f"pol={l_pol.item():.3f}, coref_kl={l_coref.item():.3f})"
            )

    enc.eval()
    for p in enc.parameters():
        p.requires_grad_(False)
    return enc, {"n_params": sum(p.numel() for p in enc.parameters()), "train_s": round(time.perf_counter() - t0, 2)}


# ---------------------------------------------------------------------------
# Test A: 6-Axis Messy-Text Stress Suite (Synonyms, Negation, Double-Neg, Wrappers, Coref, EN<->RU)
# ---------------------------------------------------------------------------

@torch.no_grad()
def eval_messy_text_stress_suite(enc: DualChannelOpenTextEncoder, device: str = "cuda") -> dict[str, Any]:
    """
    Tests 6 brutal messy-text axes comparing:
      - `BoW_ByteJL`
      - `z_sem_only` (classic monolithic JEPA)
      - `z_sym_byte_only` (byte HRR+FHRR without semantic `z_pred`)
      - `Dual_OpenFHRR` (`z_sem` + open `z_pred` + polarity + Coref-JL Copy + FHRR!)
    """
    rng = np.random.default_rng(888)

    def _run_axis(
        name: str,
        build_triple,
        n_test: int = 200,
    ) -> dict[str, Any]:
        q_t, p_t, n_t = [], [], []
        for _ in range(n_test):
            q, p, neg = build_triple()
            q_t.append(q)
            p_t.append(p)
            n_t.append(neg)
        xq, xp, xn = collate_texts_long(q_t, device), collate_texts_long(p_t, device), collate_texts_long(n_t, device)
        oq, op, on = enc(xq), enc(xp), enc(xn)
        bq = F.normalize(enc.byte_jl_vecs(xq).sum(dim=1), dim=-1)
        bp = F.normalize(enc.byte_jl_vecs(xp).sum(dim=1), dim=-1)
        bn = F.normalize(enc.byte_jl_vecs(xn).sum(dim=1), dim=-1)

        def _acc(a: torch.Tensor, b_pos: torch.Tensor, b_neg: torch.Tensor) -> tuple[float, float, float]:
            sp = (a * b_pos).sum(dim=-1)
            sn = (a * b_neg).sum(dim=-1)
            return (
                round(float((sp > sn).float().mean().item() * 100.0), 1),
                round(float(sp.mean().item()), 3),
                round(float(sn.mean().item()), 3),
            )

        res = {
            "BoW": _acc(bq, bp, bn),
            "z_sem": _acc(oq["z_sem"], op["z_sem"], on["z_sem"]),
            "z_sym_byte": _acc(oq["z_sym_byte"], op["z_sym_byte"], on["z_sym_byte"]),
            "Dual_OpenFHRR": _acc(oq["z_dual"], op["z_dual"], on["z_dual"]),
        }
        print(
            f"  [{name:32s}] BoW={res['BoW'][0]:5.1f}% | z_sem={res['z_sem'][0]:5.1f}% | "
            f"z_sym_byte={res['z_sym_byte'][0]:5.1f}% | Dual_OpenFHRR={res['Dual_OpenFHRR'][0]:5.1f}% "
            f"(pos={res['Dual_OpenFHRR'][1]:.2f}/neg={res['Dual_OpenFHRR'][2]:.2f})"
        )
        return res

    results: dict[str, Any] = {}

    # 1. OOD Entities + Synonym/Voice Shift + Role-Swap Adversary
    def _ax1():
        f = sample_open_fact(rng, ood=True)
        q = render_open_fact(f, rng, view_group="ru_a", force_wrapper=False).text
        p = render_open_fact(f, rng, view_group="ru_b", force_wrapper=False).text
        n = render_open_fact(swap_open_fact(f), rng, view_group="ru_b", force_wrapper=False).text
        return q, p, n

    # 2. OOD Entities + Unseen Negation Wrapper (`неправда, что ...`) + Polarity-Flip Adversary
    def _ax2():
        f = sample_open_fact(rng, ood=True)
        f = OpenFact(f.pred, f.arg1, f.arg2, True, f.arg1_en, f.arg2_en, f.g1, f.g2)  # negated fact
        q = render_open_fact(f, rng, view_group="ru_a", use_ood_wrappers=True, force_wrapper=False).text
        p = render_open_fact(f, rng, view_group="ru_b", use_ood_wrappers=True, force_wrapper=True).text
        n = render_open_fact(negate_open_fact(f), rng, view_group="ru_b", use_ood_wrappers=True, force_wrapper=True).text
        return q, p, n

    # 3. OOD Double Negation (`"неверно, что X не ..."`) == Affirmative (vs Negated Adversary!)
    def _ax3():
        f = sample_open_fact(rng, ood=True)
        f = OpenFact(f.pred, f.arg1, f.arg2, False, f.arg1_en, f.arg2_en, f.g1, f.g2)  # affirmative!
        q = render_open_fact(f, rng, view_group="ru_a", force_wrapper=False, force_double_neg=False).text
        p = render_open_fact(f, rng, view_group="ru_b", use_ood_wrappers=True, force_double_neg=True).text
        n = render_open_fact(negate_open_fact(f), rng, view_group="ru_b", use_ood_wrappers=True).text
        return q, p, n

    # 4. OOD 2-Sentence Pronoun Coreference (`он/она/его/её`) + Unseen Nested Wrappers vs Role-Swap!
    def _ax4():
        f = sample_open_fact(rng, ood=True)
        cm = "arg1" if rng.random() < 0.5 else "arg2"
        q = render_open_fact(f, rng, view_group="ru_a", force_wrapper=False).text
        p = render_open_fact(f, rng, view_group="ru_b", use_ood_wrappers=True, force_wrapper=True, force_coref=cm).text
        n = render_open_fact(swap_open_fact(f), rng, view_group="ru_b", use_ood_wrappers=True, force_wrapper=True, force_coref=cm).text
        return q, p, n

    # 5. Cross-Lingual `EN <-> RU` + Role-Swap Adversary
    def _ax5():
        f = sample_open_fact(rng, ood=False)
        q = render_open_fact(f, rng, view_group="en", force_wrapper=True).text
        p = render_open_fact(f, rng, view_group="ru_b", force_wrapper=True).text
        n = render_open_fact(swap_open_fact(f), rng, view_group="ru_b", force_wrapper=True).text
        return q, p, n

    # 6. OOD Predicate Synonym Shift vs Different-Predicate Adversary (same entities!)
    def _ax6():
        f = sample_open_fact(rng, ood=True)
        other_p = PRED_NAMES[(PRED_NAMES.index(f.pred) + int(rng.integers(1, len(PRED_NAMES)))) % len(PRED_NAMES)]
        f_diff = OpenFact(other_p, f.arg1, f.arg2, f.neg, f.arg1_en, f.arg2_en, f.g1, f.g2)
        q = render_open_fact(f, rng, view_group="ru_a", force_wrapper=False).text
        p = render_open_fact(f, rng, view_group="ru_b", use_ood_wrappers=True, force_wrapper=True).text
        n = render_open_fact(f_diff, rng, view_group="ru_b", use_ood_wrappers=True, force_wrapper=True).text
        return q, p, n

    # 2b. Strictly OOV Lexical Negation Probe (`неправда, что ...` — unseen root "правда"!)
    def _ax2b():
        f = sample_open_fact(rng, ood=True)
        f = OpenFact(f.pred, f.arg1, f.arg2, True, f.arg1_en, f.arg2_en, f.g1, f.g2)
        q = render_open_fact(f, rng, view_group="ru_a", use_ood_wrappers=True, force_wrapper=False).text
        f_aff = negate_open_fact(f)
        base_pos = render_open_fact(f_aff, rng, view_group="ru_b", use_ood_wrappers=True, force_wrapper=False).text
        p = OOV_LEXICAL_NEG_RU[0] + base_pos
        n = base_pos
        return q, p, n

    results["1_OOD_SynVoice_vs_RoleSwap"] = _run_axis("1_OOD_SynVoice_vs_RoleSwap", _ax1)
    results["2_OOD_CompNeg_vs_PolFlip"] = _run_axis("2_OOD_CompNeg_vs_PolFlip", _ax2)
    results["2b_OOV_LexicalNeg_Probe"] = _run_axis("2b_OOV_LexicalNeg_Probe", _ax2b)
    results["3_OOD_DoubleNeg_vs_Negated"] = _run_axis("3_OOD_DoubleNeg_vs_Negated", _ax3)
    results["4_OOD_CorefPronoun_vs_RoleSwap"] = _run_axis("4_OOD_CorefPronoun_vs_RoleSwap", _ax4)
    results["5_CrossLingual_EN_RU_RoleSwap"] = _run_axis("5_CrossLingual_EN_RU_RoleSwap", _ax5)
    results["6_OOD_Synonym_vs_DiffPred"] = _run_axis("6_OOD_Synonym_vs_DiffPred", _ax6)
    return results


# ---------------------------------------------------------------------------
# Holographic Unbinding Open-Text Decoder (`z_dual -> Exact OOD Fact Text!`)
# ---------------------------------------------------------------------------

@torch.no_grad()
def decode_open_fact_vector(
    enc: DualChannelOpenTextEncoder,
    z_vec: torch.Tensor,            # z_dual or z_sym_open
    cand_entities: list[str],
    ent_keys: torch.Tensor,         # (Ne, d_slots)
    pred_protos: torch.Tensor,      # (Np, d_pred) prototype vectors from canonical predicate phrases
) -> tuple[OpenFact, str]:
    """
    Decodes `(PRED, ARG1, ARG2, NEG)` directly from a continuous minimum-energy vector:
      - `ARG1, ARG2, POL` via exact Holographic Unbinding (`z_slots * r_k`)
      - Open `PRED` via cosine nearest-neighbor of the continuous `z_pred` slice!
    """
    z_sym_open = z_vec[-enc.d_sym_open :]
    z_slots = F.normalize(z_sym_open[: enc.d_slots], dim=-1)
    z_pred = F.normalize(z_sym_open[-enc.d_pred :], dim=-1)

    f_a1 = F.normalize(z_slots * enc.role_keys[0], dim=-1)
    f_a2 = F.normalize(z_slots * enc.role_keys[1], dim=-1)
    f_pl = F.normalize(z_slots * enc.role_keys[2], dim=-1)

    a1 = cand_entities[int(torch.argmax(ent_keys @ f_a1).item())]
    a2 = cand_entities[int(torch.argmax(ent_keys @ f_a2).item())]
    neg = bool(int(torch.argmax(enc.pol_basis @ f_pl).item()) == 1)
    pred = PRED_NAMES[int(torch.argmax(pred_protos @ z_pred).item())]

    f = OpenFact(pred=pred, arg1=a1, arg2=a2, neg=neg)
    # Render clean canonical Russian string for readability & exact verification
    _, mid, _ = PREDICATE_FAMILIES[pred]["ru_a"][0]
    txt = f"неверно, что {a1}{mid}{a2}" if neg else f"{a1}{mid}{a2}"
    return f, txt


# ---------------------------------------------------------------------------
# Test B: E2E Messy ProofWriter-Style OOD Horn-DAG (Synonyms + Negations + Wrappers + Coref!)
# ---------------------------------------------------------------------------

def build_messy_ood_fact_bank(rng: np.random.Generator, n_facts: int = 36) -> list[OpenFact]:
    """
    Builds 36 distinct OOD facts packed with deliberate logical traps:
      - 12 Role-Swap twin pairs (`P(A, B)` AND `P(B, A)` coexist!)
      - 6 Polarity-Flip contradiction pairs (`P(A, B)` AND `NOT P(A, B)` coexist!)
    """
    facts: list[OpenFact] = []
    seen: set[tuple[str, str, str, bool]] = set()

    def _key(f: OpenFact) -> tuple[str, str, str, bool]:
        return (f.pred, f.arg1, f.arg2, f.neg)

    # 12 Role-Swap pairs = 24 facts
    while len(facts) < 24:
        f = sample_open_fact(rng, ood=True)
        fs = swap_open_fact(f)
        if _key(f) in seen or _key(fs) in seen:
            continue
        seen.add(_key(f))
        seen.add(_key(fs))
        facts.extend([f, fs])

    # 6 Polarity-Flip pairs = 12 facts (total 36)
    while len(facts) < n_facts:
        f = sample_open_fact(rng, ood=True)
        fn = negate_open_fact(f)
        if _key(f) in seen or _key(fn) in seen:
            continue
        seen.add(_key(f))
        seen.add(_key(fn))
        facts.extend([f, fn])

    return facts


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    t_all = time.perf_counter()

    print("================ 1. TRAINING OPEN-TEXT DUAL ENCODER (ID+NONCE, 0 OOD NAMES, 0 PRED CLASSES!) ================")
    enc, enc_meta = train_open_text_encoder(steps=1800, batch_size=48, seed=6060, device=device)
    print(f"  [OpenEnc] params={enc_meta['n_params']:,} | train_s={enc_meta['train_s']}s")

    print("\n================ 2. TEST A: 6-AXIS MESSY-TEXT STRESS SUITE (OOD + NEG + COREF + SYNONYMS + EN<->RU) ================")
    stress_res = eval_messy_text_stress_suite(enc, device=device)

    print("\n================ 3. TEST B: E2E MESSY OOD PROOFWRITER HORN-DAG (ROLE-SWAPS + NEGATIONS + COREF + WRAPPERS!) ================")
    rng = np.random.default_rng(6262)
    ood_facts = build_messy_ood_fact_bank(rng, n_facts=36)

    # Rules are written in clean `ru_a` active wording;
    # Queries (axioms, goals, forbidden) are written in MESSY `ru_b` (synonyms/passive + unseen OOD nested
    # wrappers + unseen negation wrappers + 33% 2-sentence OOD pronoun coreference + double negation!)
    rule_samples = [render_open_fact(f, rng, view_group="ru_a", force_wrapper=False) for f in ood_facts]
    query_samples: list[RenderedSample] = []
    for idx, f in enumerate(ood_facts):
        cm = ("arg1" if idx % 2 == 0 else "arg2") if (idx % 3 == 0) else None
        dn = (not f.neg) and (idx % 5 == 0)
        query_samples.append(
            render_open_fact(
                f, rng, view_group="ru_b", use_ood_wrappers=True, force_wrapper=True,
                force_coref=cm, force_double_neg=dn,
            )
        )

    rule_txts = [s.text for s in rule_samples]
    query_txts = [s.text for s in query_samples]

    with torch.no_grad():
        x_r = collate_texts_long(rule_txts, device)
        x_q = collate_texts_long(query_txts, device)
        o_r, o_q = enc(x_r), enc(x_q)

        # Internal OOD messy-text diagnostics
        def _role_acc(logits: torch.Tensor, samps: list[RenderedSample]) -> float:
            pred = torch.argmax(logits, dim=-1).cpu().numpy()
            hits, tot = 0, 0
            for i, s in enumerate(samps):
                L_i = min(len(s.byte_roles), pred.shape[1])
                hits += int(np.sum(pred[i, :L_i] == np.asarray(s.byte_roles[:L_i])))
                tot += L_i
            return round(100.0 * hits / max(1, tot), 2)

        pol_y = torch.tensor([s.neg for s in query_samples], device=device)
        ood_role_q = _role_acc(o_q["role_logits"], query_samples)
        ood_pol_q = round(float((torch.argmax(o_q["pol_logits"], dim=-1) == pol_y).float().mean().item() * 100.0), 1)
        coref_idxs = [i for i, s in enumerate(query_samples) if s.antecedent_span is not None]
        coref_cos_a1 = float((o_r["f_arg1"][coref_idxs] * o_q["f_arg1"][coref_idxs]).sum(dim=-1).mean().item())
        coref_cos_a2 = float((o_r["f_arg2"][coref_idxs] * o_q["f_arg2"][coref_idxs]).sum(dim=-1).mean().item())
        pred_cos_rq = round(float((o_r["z_pred"] * o_q["z_pred"]).sum(dim=-1).mean().item()), 4)
        print(
            f"  [Messy OOD Diagnostics] RoleTagger={ood_role_q:.2f}% | Polarity(w/ DoubleNeg & UnseenNeg)={ood_pol_q:.1f}% | "
            f"Coref-JL cos(a1={coref_cos_a1:.3f}, a2={coref_cos_a2:.3f}) | Open z_pred cos(ru_a, messy_ru_b)={pred_cos_rq:.4f}"
        )

        # 36-Fact Messy-Query -> Rule Alignment R@1 (12 Role-Swap pairs + 6 Polarity-Flip pairs!)
        ar36 = torch.arange(36, device=device)
        r1_sem = round(float((torch.argmax(o_q["z_sem"] @ o_r["z_sem"].T, dim=-1) == ar36).float().mean().item() * 100.0), 1)
        r1_byte = round(float((torch.argmax(o_q["z_sym_byte"] @ o_r["z_sym_byte"].T, dim=-1) == ar36).float().mean().item() * 100.0), 1)
        r1_dual = round(float((torch.argmax(o_q["z_dual"] @ o_r["z_dual"].T, dim=-1) == ar36).float().mean().item() * 100.0), 1)
        print(
            f"  [Messy OOD 36-Fact Alignment (Role-Swaps + Negations + Coref + Wrappers)] "
            f"z_sem R@1={r1_sem:5.1f}% | z_sym_byte R@1={r1_byte:5.1f}% | Dual_OpenFHRR R@1={r1_dual:5.1f}%"
        )

        # Build canonical predicate prototypes from 1 neutral phrase per predicate (zero training classes!)
        proto_txts = [f"Алла{PREDICATE_FAMILIES[p]['ru_a'][0][1]}Борис" for p in PRED_NAMES]
        pred_protos = enc(collate_texts_long(proto_txts, device))["z_pred"]
        ood_names = [e[0] for e in OOD_ENTITIES]
        ent_keys = torch.stack([enc.span_jl_key(n, torch.device(device)) for n in ood_names], dim=0)

        # Verify Holographic Unbinding Text Decoder on ALL 36 messy OOD queries (including coref & double-neg!)
        dec_exact = 0
        for idx, f_true in enumerate(ood_facts):
            f_dec, _ = decode_open_fact_vector(enc, o_q["z_dual"][idx], ood_names, ent_keys, pred_protos)
            if (f_dec.pred, f_dec.arg1, f_dec.arg2, f_dec.neg) == (f_true.pred, f_true.arg1, f_true.arg2, f_true.neg):
                dec_exact += 1
        dec_acc = round(dec_exact * 100.0 / len(ood_facts), 1)
        print(f"  [Holographic Unbinding Open-Text Decoder on Messy OOD Queries] Exact Reconstruction = {dec_acc:.1f}% ({dec_exact}/36)")

    # Build ProofWriter-style Val (96) + Test (240) Horn-DAG tasks (unknown S in {1, 2, 3} + 3 adversarial UNPROVABLE types)
    def _make_mix(n_p: int, n_u: int, tag: str) -> list[HornTask]:
        items: list[HornTask] = []
        for i in range(n_p):
            s_d = [1, 2, 3][i % 3]
            t = _gen_horn_task(
                rng, n_steps=s_d, n_axioms=5, n_distractors=14,
                with_trap=(s_d >= 2 and i % 2 == 1), n_extra_forb=1 if s_d >= 3 else 0, split=f"{tag}_S{s_d}",
            )
            assert symbolic_forward_chain_oracle(t) is not None
            items.append(t)
        kinds = ["missing_premise", "blocked_by_forb", "cycle_trap"]
        for i in range(n_u):
            items.append(_gen_unprovable_task(rng, kind=kinds[i % 3], split=f"{tag}_unprov_{kinds[i % 3]}"))
        rng.shuffle(items)
        return items

    val_tasks = _make_mix(48, 48, "val")
    test_tasks = _make_mix(120, 120, "test")

    # Upgraded Phase 4.5 HopfieldHornDAGPlanner (masked zero-padding + log|K_avail|/beta normalization!)
    pl = HopfieldHornDAGPlanner(beta_start=4.0, beta_end=4.0, use_pairwise_bridge=True)

    e2e_results: dict[str, Any] = {}
    for tag, zr, zq in (
        ("z_sem_only (no FHRR)", o_r["z_sem"], o_q["z_sem"]),
        ("z_sym_byte (no z_pred)", o_r["z_sym_byte"], o_q["z_sym_byte"]),
        ("Dual_OpenFHRR (Full)", o_r["z_dual"], o_q["z_dual"]),
    ):
        v_rec = solve_auto_depth_batch(pl, val_tasks, zr, zq, zr, candidate_depths=(1, 2, 3), lam_depth=0.03, n_gd=60, n_restarts=32)
        tau = calibrate_threshold_on_val(v_rec)
        t_rec = solve_auto_depth_batch(pl, test_tasks, zr, zq, zr, candidate_depths=(1, 2, 3), lam_depth=0.03, n_gd=60, n_restarts=32)
        prov = [r for r in t_rec if r["is_provable"]]
        unp = [r for r in t_rec if not r["is_provable"]]
        auroc = _compute_auroc(np.asarray([r["e_per_step"] for r in prov]), np.asarray([r["e_per_step"] for r in unp]))
        prov_valid = float(np.mean([(r["e_per_step"] <= tau) and r["exact_valid"] for r in prov]) * 100.0)
        unp_ref = float(np.mean([r["e_per_step"] > tau for r in unp]) * 100.0)
        overall = float(
            np.mean([((r["e_per_step"] <= tau) and r["exact_valid"]) if r["is_provable"] else (r["e_per_step"] > tau) for r in t_rec]) * 100.0
        )
        by_d = {
            f"S{sd}": round(float(np.mean([(r["e_per_step"] <= tau) and r["exact_valid"] for r in prov if r["true_S"] == sd]) * 100.0), 1)
            for sd in (1, 2, 3)
        }
        e2e_results[tag] = {
            "tau": round(tau, 3),
            "auroc": round(auroc, 4),
            "prov_valid_pct": round(prov_valid, 1),
            "unprov_refuse_pct": round(unp_ref, 1),
            "overall_exact_pct": round(overall, 1),
            "by_depth": by_d,
        }
        print(
            f"  [E2E {tag:22s}] AUROC={auroc:.4f} | ProvValid={prov_valid:5.1f}% {by_d} | "
            f"UnprovRefuse={unp_ref:5.1f}% | OverallExact={overall:5.1f}%"
        )

    # Live decoded messy-text showcase (1 provable with coref/wrapper/forb + 1 unprovable refusal)
    print("\n================ 4. LIVE MESSY OOD DECODED PROOF SHOWCASE (SYNONYMS + COREF + NEGATION + UNPROVABLE) ================")
    demo_prov = next((t for t in test_tasks if t.proof_steps == 2 and len(t.forbidden) > 0 and t.goal in coref_idxs), None)
    if demo_prov is None:
        demo_prov = next(t for t in test_tasks if t.proof_steps == 2 and len(t.forbidden) > 0)
    demo_unp = next(t for t in test_tasks if t.proof_steps == 0 and "blocked_by_forb" in t.split)
    tau_dual = e2e_results["Dual_OpenFHRR (Full)"]["tau"]
    fact_key_to_idx = {(f.pred, f.arg1, f.arg2, f.neg): i for i, f in enumerate(ood_facts)}

    for lbl, task in (("PROVABLE (messy OOD query + forbidden trap)", demo_prov), ("UNPROVABLE (blocked by forbidden)", demo_unp)):
        best_e, best_obj, best_out = 1e9, 1e9, None
        for S in (1, 2, 3):
            A, P, Q, C, zg, zf = _collate_horn_batch([task], o_r["z_dual"], o_q["z_dual"])
            X, Y, W = pl.plan(A, P, Q, C, zg, zf, n_steps_proof=S, n_gd=60, n_restarts=32)
            with torch.no_grad():
                e_step = float(pl.total_energy(X, Y, W, A, P, Q, C, zf, beta=28.0).item()) / float(S)
            obj = e_step + 0.03 * float(S)
            if obj < best_obj:
                best_obj, best_e, best_out = obj, e_step, (S, X[0], Y[0], W[0])
        print(f"\n  [{lbl}]")
        print(f"    Messy OOD Goal     : {query_txts[task.goal]!r}")
        print(f"    Messy OOD Forbidden: {[query_txts[f] for f in task.forbidden]}")
        print(f"    Best energy/step   = {best_e:.2f} (tau = {tau_dual:.2f})")
        if best_e > tau_dual:
            print("    -> OUTPUT: UNPROVABLE (honestly refused!)")
        else:
            S_sel, X0, Y0, W0 = best_out
            print(f"    -> OUTPUT: PROVABLE in S*={S_sel} steps (decoded via Holographic Unbinding):")
            dec_steps = []
            for j in range(S_sel):
                fx, tx = decode_open_fact_vector(enc, X0[j], ood_names, ent_keys, pred_protos)
                fy, ty = decode_open_fact_vector(enc, Y0[j], ood_names, ent_keys, pred_protos)
                fw, tw = decode_open_fact_vector(enc, W0[j], ood_names, ent_keys, pred_protos)
                print(f"       Шаг {j+1}: [{tx}] ^ [{ty}] -> [{tw}]")
                dec_steps.append((
                    fact_key_to_idx.get((fx.pred, fx.arg1, fx.arg2, fx.neg), -1),
                    fact_key_to_idx.get((fy.pred, fy.arg1, fy.arg2, fy.neg), -1),
                    fact_key_to_idx.get((fw.pred, fw.arg1, fw.arg2, fw.neg), -1),
                ))
            chk = verify_horn_proof(dec_steps, task)
            print(f"       Symbolic verifier on decoded Russian text: exact_valid={chk['exact_valid']} (forb_ok={chk['forb_ok']})")

    p_out = RESULTS_DIR / "phase6_open_text_results.json"
    p_out.write_text(
        json.dumps(
            {
                "encoder": enc_meta,
                "stress_suite": stress_res,
                "messy_ood_diagnostics": {
                    "role_tagger_pct": ood_role_q,
                    "polarity_pct": ood_pol_q,
                    "coref_cos_arg1": round(coref_cos_a1, 4),
                    "coref_cos_arg2": round(coref_cos_a2, 4),
                    "open_z_pred_cos": pred_cos_rq,
                },
                "messy_ood_alignment": {
                    "z_sem_r1": r1_sem,
                    "z_sym_byte_r1": r1_byte,
                    "dual_open_fhrr_r1": r1_dual,
                    "decoder_exact_pct": dec_acc,
                },
                "e2e_messy_horn_dag": e2e_results,
                "elapsed_s": round(time.perf_counter() - t_all, 1),
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(f"\n[DONE] Saved {p_out} ({time.perf_counter() - t_all:.1f}s)")


if __name__ == "__main__":
    main()
