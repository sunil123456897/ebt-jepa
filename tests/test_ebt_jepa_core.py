"""Core verification suite for `ebt_jepa` (`tests/test_ebt_jepa_core.py`)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

from ebt_jepa import (
    ByteSpanVSAEncoder,
    EBTJEPAReasoner,
    FHRRAtomProjector,
    HopfieldHornDAGPlanner,
    HornProblem,
    IntraWordByteJL,
    VectorSlotAtom,
    collate_horn_problems,
    encode_word_bytes_batch,
    ground_episode,
    hopfield_cleanup,
    parse_canonical_lines,
    parse_canonical_logic,
    parse_query_spec,
    make_byte_jl_vec_fn,
    score_relational_fol_vsa,
    solve_disjunctive_cosine_fc,
    solve_vector_episode_zero_llm,
    tokenize_words,
    verify_symbolic_tfu,
)

ROOT = Path(__file__).resolve().parent.parent


def test_intraword_byte_jl_position_invariance_utf8() -> None:
    """Intra-word Byte-JL must map unseen Cyrillic/ASCII tokens identically regardless of surrounding words."""
    jl = IntraWordByteJL(d_out=128, seed=2026)
    v_standalone = jl.encode_strings(["Ксенон", "код-Z9Q4"], device="cpu")
    # Extract exact word byte spans embedded inside active vs passive sentences
    s_act = "Ксенон передал код-Z9Q4 для Орион"
    s_pas = "Орион получил код-Z9Q4 от Ксенон"
    from ebt_jepa.fhrr import collate_utf8_bytes

    for word, ref in (("Ксенон", v_standalone[0]), ("код-Z9Q4", v_standalone[1])):
        w_bytes = word.encode("utf-8")
        for sent in (s_act, s_pas):
            sb = sent.encode("utf-8")
            idx = sb.index(w_bytes)
            ids = collate_utf8_bytes([sent], device="cpu")
            bv = jl.byte_vectors(ids)[0, idx : idx + len(w_bytes)].sum(dim=0)
            cos = float((F.normalize(bv, dim=-1) * ref).sum().item())
            assert cos > 0.9999, f"Expected exact intra-word invariance, got cos={cos} for {word!r} in {sent!r}"


def test_fhrr_negation_and_roleswap_orthogonality() -> None:
    """FHRR phase-binding must keep P vs NOT P and Role-Swap (A->B vs B->A) near-orthogonal."""
    jl = IntraWordByteJL(d_out=128, seed=2026)
    fhrr = FHRRAtomProjector(d_emb=128, d_freq=128, seed=7070)

    e_sub = jl.encode_strings(["Ксенон", "Ксенон", "Орион"], device="cpu")
    e_prd = jl.encode_strings(["открыл код-Z9Q4 для Орион", "открыл код-Z9Q4 для Орион", "открыл код-Z9Q4 для Ксенон"], device="cpu")
    pol = torch.tensor([0, 1, 0], dtype=torch.long)

    Z = fhrr.bind(e_sub, e_prd, pol)
    cos_neg = float((Z[0] * Z[1]).sum().item())
    cos_swp = float((Z[0] * Z[2]).sum().item())
    assert abs(cos_neg) < 0.20, f"P vs NOT P not orthogonal: cos={cos_neg}"
    assert abs(cos_swp) < 0.20, f"Role-Swap not orthogonal: cos={cos_swp}"


def test_episodic_hopfield_cleanup_recovers_noisy_slot() -> None:
    """1-step Episodic Hopfield Cleanup must pull noisy vectors back onto their true attractor."""
    g = torch.Generator().manual_seed(42)
    M = F.normalize(torch.randn(16, 128, generator=g), dim=-1)
    noise = F.normalize(torch.randn(16, 128, generator=g), dim=-1)
    noisy = F.normalize(0.75 * M + 0.66 * noise, dim=-1)
    cos_before = float((noisy * M).sum(dim=-1).mean().item())
    cleaned = hopfield_cleanup(noisy, M, beta=20.0, n_steps=1)
    cos_after = float((cleaned * M).sum(dim=-1).mean().item())
    assert cos_before < 0.80
    assert cos_after > 0.99, f"Cleanup failed to recover signal: {cos_before:.3f} -> {cos_after:.3f}"


def test_masked_horn_batch_padding_invariance() -> None:
    """Zero-padded batching in HopfieldHornDAGPlanner must produce identical energy to unpadded single-item eval."""
    g = torch.Generator().manual_seed(7)
    Z = F.normalize(torch.randn(12, 64, generator=g), dim=-1)
    p_short = HornProblem(axioms=[0, 1], rules=[(0, 1, 2)], goal=2, forbidden=[3])
    p_long = HornProblem(axioms=[0, 1, 4, 5], rules=[(0, 1, 2), (2, 4, 6), (6, 5, 7)], goal=7, forbidden=[3, 8])

    pl = HopfieldHornDAGPlanner(beta_start=4.0, beta_end=4.0, use_pairwise_bridge=True)
    A1, P1, Q1, C1, g1, f1 = collate_horn_problems([p_short], Z, Z)
    Ab, Pb, Qb, Cb, gb, fb = collate_horn_problems([p_short, p_long], Z, Z)

    X_eval = Z[[0]].unsqueeze(0)
    Y_eval = Z[[1]].unsqueeze(0)
    W_eval = Z[[2]].unsqueeze(0)
    e_single = float(pl.total_energy(X_eval, Y_eval, W_eval, A1, P1, Q1, C1, f1, beta=28.0).item())
    e_batched = float(
        pl.total_energy(
            X_eval.expand(2, -1, -1),
            Y_eval.expand(2, -1, -1),
            W_eval.expand(2, -1, -1),
            Ab, Pb, Qb, Cb, fb,
            beta=28.0,
        )[0].item()
    )
    assert abs(e_single - e_batched) < 1e-5, f"Padding leaked into energy: single={e_single} vs batched={e_batched}"


def test_reasoner_true_false_unknown_and_forbidden_refusal() -> None:
    """End-to-end EBTJEPAReasoner (default cosine_fc AND legacy hopfield_gd) must solve True, False, Unknown, and Forbidden with traced proofs."""
    torch.manual_seed(123)
    rules_txt = """
    FACT: Erin | is cold | +
    FACT: Erin | is round | +
    RULE: X | is round | + ; X | is cold | + => X | is blue | +
    RULE: X | is blue | + => X | is furry | +
    """
    for backend in ("cosine_fc", "hopfield_gd"):
        reasoner = EBTJEPAReasoner(
            embedder="byte_jl",
            backend=backend,
            tau=-9.55 if backend == "cosine_fc" else -9.70,
            max_depth=2,
            n_commit_waves=3,
            n_gd=45,
            n_restarts=16,
            device="cpu",
        )
        # 1. Multi-step True (depth=2) with non-empty traced proof
        r_true = reasoner.solve_canonical(rules_txt, "QUERY: Erin | is furry | +")
        assert r_true["answer"] == "True", (backend, r_true)
        assert r_true["selected_depth"] == 2, (backend, r_true)
        assert len(r_true["proof"]) == 2, (backend, r_true)
        assert "erin is furry" in r_true["proof"][-1], (backend, r_true)

        # 2. Negated query -> False (proves Erin is furry)
        r_false = reasoner.solve_canonical(rules_txt, "QUERY: Erin | is furry | -")
        assert r_false["answer"] == "False", (backend, r_false)
        assert len(r_false["proof"]) == 2, (backend, r_false)

        # 3. Unprovable query -> Unknown
        r_unk = reasoner.solve_canonical(rules_txt, "QUERY: Erin | is kind | +")
        assert r_unk["answer"] == "Unknown", (backend, r_unk)

        # 4. Forbidden intermediate lemma blocks proof -> Unknown
        r_forb = reasoner.solve_canonical(rules_txt, "QUERY: Erin | is furry | +", "FACT: Erin | is blue | +")
        assert r_forb["answer"] == "Unknown", (backend, r_forb)

    # 5. Cross-check against symbolic verifier
    rf, rr = parse_canonical_lines(rules_txt)
    qf, _ = parse_canonical_lines("QUERY: Erin | is furry | +")
    assert verify_symbolic_tfu(ground_episode(rf, rr, qf[0])) == "True"


def test_deep_5hop_branching_dag_traced_proof_and_forbidden() -> None:
    """Default cosine_fc AND legacy hopfield_gd must solve a deep 5-hop branching DAG with non-empty traced proofs AND reject forbidden paths."""
    torch.manual_seed(321)
    rules_txt = """
    FACT: Alpha | is p0 | +
    FACT: Alpha | is q0 | +
    RULE: X | is p0 | + ; X | is q0 | + => X | is p1 | +
    RULE: X | is p1 | + => X | is p2 | +
    RULE: X | is p2 | + ; X | is p0 | + => X | is p3 | +
    RULE: X | is p3 | + => X | is p4 | +
    RULE: X | is p4 | + ; X | is p2 | + => X | is goal | +
    """
    for backend in ("cosine_fc", "hopfield_gd"):
        reasoner = EBTJEPAReasoner(
            embedder="byte_jl",
            backend=backend,
            tau=-9.55 if backend == "cosine_fc" else -9.70,
            max_depth=2,
            n_commit_waves=4,
            n_gd=45,
            n_restarts=16,
            device="cpu",
        )
        r_ok = reasoner.solve_canonical(rules_txt, "QUERY: Alpha | is goal | +")
        assert r_ok["answer"] == "True", (backend, r_ok)
        assert len(r_ok["proof"]) >= 5, f"Expected full traced 5-step proof for {backend}, got {r_ok}"
        assert "alpha is goal" in r_ok["proof"][-1], (backend, r_ok)

        r_blk = reasoner.solve_canonical(rules_txt, "QUERY: Alpha | is goal | +", "FACT: Alpha | is p3 | +")
        assert r_blk["answer"] == "Unknown", (backend, r_blk)


def test_implicative_query_deduction_and_sound_refutation() -> None:
    """Implicative queries `P => Q` must use Deduction Theorem for True and require `T |- P ^ NOT Q` for False."""
    reasoner = EBTJEPAReasoner(embedder="byte_jl", backend="cosine_fc", tau=-9.55, device="cpu")
    q_line = "RULE: Bonnie | is a student | + => Bonnie | is engaged | +"

    # 1. Entailed implication (P => mid => Q): True even though P is not in base axioms
    t_true = """
    RULE: X | is a student | + => X | attends events | +
    RULE: X | attends events | + => X | is engaged | +
    """
    r_true = reasoner.solve_canonical(t_true, q_line)
    assert r_true["answer"] == "True", r_true
    assert len(r_true["proof"]) == 2, r_true
    rf, rr = parse_canonical_lines(t_true)
    q_prems, q_atom = parse_query_spec(q_line)  # type: ignore[misc]
    assert verify_symbolic_tfu(ground_episode(rf, rr, q_atom, query_prems=q_prems)) == "True"

    # 2. Sound refutation: T proves BOTH P and NOT Q -> False
    t_false = """
    FACT: Bonnie | is a student | +
    RULE: X | is a student | + => X | is engaged | -
    """
    r_false = reasoner.solve_canonical(t_false, q_line)
    assert r_false["answer"] == "False", r_false
    rf2, rr2 = parse_canonical_lines(t_false)
    assert verify_symbolic_tfu(ground_episode(rf2, rr2, q_atom, query_prems=q_prems)) == "False"

    # 3. Soundness guard: T proves `P => NOT Q`, but P itself is NOT proved -> must NOT claim False!
    t_unk = """
    RULE: X | is a student | + => X | is engaged | -
    """
    r_unk = reasoner.solve_canonical(t_unk, q_line)
    assert r_unk["answer"] == "Unknown", r_unk
    rf3, rr3 = parse_canonical_lines(t_unk)
    assert verify_symbolic_tfu(ground_episode(rf3, rr3, q_atom, query_prems=q_prems)) == "Unknown"


def test_disjunctive_case_split_reductio_and_consistency_guard() -> None:
    """Disjunctive VSA solver must prove by case-splitting & reductio while blocking explosion on inconsistent bases."""
    jl = IntraWordByteJL(d_out=128, seed=2026)
    fhrr = FHRRAtomProjector(d_emb=128, d_freq=128, seed=7070)

    def _run(raw_logic: str, query: str) -> dict:
        rf, rr, rd = parse_canonical_logic(raw_logic)
        qp, qa = parse_query_spec(query)  # type: ignore[misc]
        ep = ground_episode(rf, rr, qa, query_prems=qp, raw_disjunctions=rd)
        atoms = list(ep["axioms"]) + [ep["q_atom"], ep["neg_q_atom"]]
        for p, q, c in ep["rules"]:
            atoms.extend([p, q, c])
        for d in ep["disjunctions"]:
            atoms.extend(list(d))
        # Ensure every atom has its paired negation in Z for contradiction checks
        full_atoms = []
        for a in atoms:
            full_atoms.append(a)
            full_atoms.append((a[0], a[1], 1 - a[2]))
        uniq = list(dict.fromkeys(full_atoms))
        a2i = {a: i for i, a in enumerate(uniq)}
        neg_map = {a2i[a]: a2i[(a[0], a[1], 1 - a[2])] for a in uniq}
        strs = sorted({a[0] for a in uniq} | {a[1] for a in uniq})
        sv = dict(zip(strs, jl.encode_strings(strs, device="cpu")))
        Z = fhrr.bind(
            torch.stack([sv[a[0]] for a in uniq]),
            torch.stack([sv[a[1]] for a in uniq]),
            torch.tensor([a[2] for a in uniq], dtype=torch.long),
        )
        prob = HornProblem(
            axioms=[a2i[a] for a in ep["axioms"]],
            rules=[(a2i[p], a2i[q], a2i[c]) for p, q, c in ep["rules"]],
            goal=a2i[ep["q_atom"]],
        )
        disjs = [tuple(a2i[a] for a in d) for d in ep["disjunctions"]]
        return solve_disjunctive_cosine_fc(prob, Z, disjunctions=disjs, neg_map=neg_map, contra_cos_threshold=0.95)

    # 1. Pure case-splitting: (A || B), (A => C), (B => C) |- C
    r_split = _run(
        """
        DISJ: Rina | is student | + || Rina | is teacher | +
        RULE: Rina | is student | + => Rina | has badge | +
        RULE: Rina | is teacher | + => Rina | has badge | +
        """,
        "QUERY: Rina | has badge | +",
    )
    assert r_split["max_cos"] > 0.99 and r_split["method"] == "disj_case_split", r_split

    # 2. Reductio ad absurdum: (NOT G => A), (NOT G => NOT A) |- G
    r_red = _run(
        """
        RULE: Rina | is awake | - => Rina | drinks coffee | +
        RULE: Rina | is awake | - => Rina | drinks coffee | -
        """,
        "QUERY: Rina | is awake | +",
    )
    assert r_red["max_cos"] > 0.99 and r_red["method"] == "reductio", r_red

    # 3. Consistency guard: inconsistent base (A and NOT A) must NOT prove unrelated goal G!
    r_guard = _run(
        """
        FACT: Rina | drinks coffee | +
        FACT: Rina | drinks coffee | -
        """,
        "QUERY: Rina | lives on mars | +",
    )
    assert r_guard["method"] == "base_inconsistent_guard", r_guard
    assert r_guard["max_cos"] < 0.30, r_guard

    # 4. k-ary Disjunctive Unit Propagation (FOLIO-style 4-way disjunction with 3 disjuncts falsified)
    r_up = _run(
        """
        DISJ: Tom | is eastern | + || Tom | is osceola | + || Tom | is goulds | + || Tom | is ocellated | +
        FACT: Tom | is eastern | -
        FACT: Tom | is osceola | -
        FACT: Tom | is goulds | -
        """,
        "QUERY: Tom | is ocellated | +",
    )
    assert r_up["max_cos"] > 0.99 and r_up["method"] == "unit_propagation", r_up


def test_relational_2ary_fhrr_roleswap_and_fol_refutation() -> None:
    """2-ary FHRR binding must orthogonalize P(A,B) vs P(B,A) and solve multi-quantifier 2-ary FOL."""
    jl = IntraWordByteJL(d_out=128, seed=2026)
    fhrr = FHRRAtomProjector(d_emb=128, d_freq=128, seed=7070)

    # 1. Binary Role-Swap orthogonality: Knows(Katya, Danil) vs Knows(Danil, Katya)
    e_s = jl.encode_strings(["katya", "danil", "katya"], device="cpu")
    e_p = jl.encode_strings(["knows", "knows", "knows"], device="cpu")
    e_o = jl.encode_strings(["danil", "katya", "danil"], device="cpu")
    pol = torch.tensor([0, 0, 1], dtype=torch.long)
    Z = fhrr.bind(e_s, e_p, pol, e_obj=e_o)
    assert abs(float((Z[0] * Z[1]).sum().item())) < 0.20, "2-ary role-swap P(A,B) vs P(B,A) not orthogonal!"
    assert abs(float((Z[0] * Z[2]).sum().item())) < 0.20, "2-ary negation P(A,B) vs NOT P(A,B) not orthogonal!"

    # 2. 2-ary multi-quantifier FOL refutation (Universal language -> False for Knows(danil, langA))
    vec_fn = make_byte_jl_vec_fn(jl, device="cpu")
    premises = [
        "Universal(langA)",
        "∀x ∀y ∀z (Universal(z) ∧ Knows(x, z) ∧ Knows(y, z) → Communicate(x, y))",
        "¬Communicate(katya, danil)",
        "Knows(katya, langA)",
    ]
    et, ef, meta = score_relational_fol_vsa(premises, "Knows(danil, langA)", fhrr, vec_fn)
    assert meta["parse_ok"] and not meta["base_inconsistent"], meta
    assert ef <= -9.50 and et > -5.0, f"Expected False refutation, got et={et}, ef={ef}"

    # 3. Existential conclusion via refutation: ∃x (Czech(x) ∧ Published(x, book1946)) -> True
    prems2 = [
        "Czech(miroslav)",
        "Published(miroslav, book1946)",
    ]
    et2, ef2, _ = score_relational_fol_vsa(prems2, "∃x (Czech(x) ∧ Published(x, book1946))", fhrr, vec_fn)
    assert et2 <= -9.50 and ef2 > -5.0, f"Expected True existential, got et={et2}, ef={ef2}"

    # 4. Unprovable query -> Unknown
    et3, ef3, _ = score_relational_fol_vsa(prems2, "Loves(miroslav, music)", fhrr, vec_fn)
    assert et3 > -5.0 and ef3 > -5.0, f"Expected Unknown, got et={et3}, ef={ef3}"


def test_brick1_byte_span_encoder_shapes_and_zero_llm_vector_grounding() -> None:
    """Brick 1 ByteSpanVSAEncoder must be 10-20M non-autoregressive AND ground unseen OOD entities purely in vector space."""
    enc = ByteSpanVSAEncoder(d_model=384, n_heads=6, n_enc_layers=6, n_dec_layers=2, d_ff=1536)
    n_params = sum(p.numel() for p in enc.parameters())
    assert 10_000_000 <= n_params <= 20_000_000, f"Unexpected param count: {n_params}"

    sents = ["Zorv-9X is cold.", "If someone is cold and Ксенон-77 is round then they are blue."]
    wls = [tokenize_words(s) for s in sents]
    bids, wmask = encode_word_bytes_batch(wls, device="cpu")
    out = enc(bids, wmask)
    assert out["sent_rule_logits"].shape == (2,)
    assert out["slot_active_logits"].shape == (2, 4)
    assert out["slot_subj_mode_logits"].shape == (2, 4, 3)
    assert out["subj_logits"].shape == (2, 4, bids.size(1))
    assert all(torch.isfinite(v).all() for v in out.values())

    # Test pure vector grounding & VSA reasoning on unseen OOD entities (Zorv-9X)
    from ebt_jepa.slot_encoder import SUBJ_SPAN, SUBJ_VAR_X

    jl = IntraWordByteJL(d_out=128, seed=2026)
    fhrr = FHRRAtomProjector(d_emb=128, d_freq=128, seed=7070)
    enc_s = lambda t: jl.encode_strings([t], device="cpu")[0]
    z_ent = enc_s("zorv-9x")
    z_zero = torch.zeros(128)

    theory_slots = [
        (False, [
            VectorSlotAtom(SUBJ_SPAN, z_ent, enc_s("cold"), 0, "zorv-9x cold"),
            VectorSlotAtom(SUBJ_SPAN, z_ent, enc_s("round"), 0, "zorv-9x round"),
        ]),
        (True, [
            VectorSlotAtom(SUBJ_VAR_X, z_zero, enc_s("cold"), 0, "X cold"),
            VectorSlotAtom(SUBJ_VAR_X, z_zero, enc_s("round"), 0, "X round"),
            VectorSlotAtom(SUBJ_VAR_X, z_zero, enc_s("blue"), 0, "X blue"),
        ]),
    ]
    r_t = solve_vector_episode_zero_llm(theory_slots, (False, [VectorSlotAtom(SUBJ_SPAN, z_ent, enc_s("blue"), 0, "zorv-9x blue")]), jl, fhrr)
    r_f = solve_vector_episode_zero_llm(theory_slots, (False, [VectorSlotAtom(SUBJ_SPAN, z_ent, enc_s("blue"), 1, "NOT(zorv-9x blue)")]), jl, fhrr)
    r_u = solve_vector_episode_zero_llm(theory_slots, (False, [VectorSlotAtom(SUBJ_SPAN, z_ent, enc_s("kind"), 0, "zorv-9x kind")]), jl, fhrr)
    assert r_t["answer"] == "True" and len(r_t["proof"]) == 1, r_t
    assert r_f["answer"] == "False", r_f
    assert r_u["answer"] == "Unknown" and r_u["proof"] == [], r_u


def test_brick_v_editable_vsa_memory_10k_revisions_morphology_and_rollback() -> None:
    """Brick V EditableVSAMemory: 10K near-twin scale, belief revision, cascading retract, alt support, morphology & rollback."""
    from ebt_jepa import EditableVSAMemory

    mem = EditableVSAMemory(d_emb=128, d_freq=128, device="cpu")

    # 1. Load 10,000 distractor facts with near-twin IDs (Ent_00000 .. Ent_09999)
    n_dist = 10_000
    subjs = [f"Ent_{i:05d}" for i in range(n_dist)]
    preds = ["is blue" if (i % 2 == 0) else "is metallic" for i in range(n_dist)]
    e_s = mem.jl.encode_strings([s.lower() for s in subjs], "cpu")
    e_p = mem.jl.encode_strings(preds, "cpu")
    pols = torch.zeros(n_dist, dtype=torch.long)
    mem.batch_insert_facts_vec(e_s, e_p, pols, revise=False)
    assert mem.n_active_facts == n_dist

    # Add 4-hop chain rules + alternate support + cross-entity constant rule
    r1 = mem.insert_rule_str([("X", "is blue", 0)], ("X", "is cold", 0))
    r2 = mem.insert_rule_str([("X", "is cold", 0)], ("X", "is heavy", 0))
    r3 = mem.insert_rule_str([("X", "is heavy", 0)], ("X", "runs through the circuit", 0))
    r_alt = mem.insert_rule_str([("X", "is titanium", 0)], ("X", "is heavy", 0))
    # Cross-entity constant rule (BirdsElec style)
    mem.upsert_fact_str("the circuit", "has the switch", 0)
    mem.upsert_fact_str("the switch", "is on", 0)
    mem.insert_rule_str([("the circuit", "has the switch", 0), ("the switch", "is on", 0)], ("the circuit", "is complete", 0))

    rev_before_edits = mem.current_revision

    # 2. Near-twin separation: Ent_00412 is blue (4-hop True), Ent_00413 is metallic (NOT blue -> Unknown!)
    res_412 = mem.query_str("Ent_00412", "runs through the circuit", 0)
    res_413 = mem.query_str("Ent_00413", "runs through the circuit", 0)
    assert res_412.verdict == "True" and len(res_412.proof_steps) == 3, res_412
    assert res_412.cone_n_facts == 1, f"Near-twin bleed detected! cone_n_facts={res_412.cone_n_facts}"
    assert res_413.verdict == "Unknown", f"Near-twin false positive on Ent_00413: {res_413}"

    # 3. Morphological soft unification + honest Unknown refusal (gated cleanup must NOT snap unseen pred)
    res_morph = mem.query_str("Ent_00412", "run through the circuit", 0)
    res_unk = mem.query_str("Ent_00412", "is purple", 0)
    assert res_morph.verdict == "True", f"Morphological drift failed: {res_morph}"
    assert res_unk.verdict == "Unknown", f"Gated cleanup falsely snapped unseen predicate: {res_unk}"

    # 4. Cross-entity constant rule works inside 10K memory
    res_elec = mem.query_str("the circuit", "is complete", 0)
    assert res_elec.verdict == "True" and res_elec.cone_n_facts == 2, res_elec

    # 5. Instant Belief Revision (flip Ent_00412: blue -> NOT blue) cascades through all 3 hops!
    mem.upsert_fact_str("Ent_00412", "is blue", 1)
    assert mem.query_str("Ent_00412", "is blue", 0).verdict == "False"
    assert mem.query_str("Ent_00412", "runs through the circuit", 0).verdict == "Unknown"

    # 6. Alternate support preservation: add titanium -> heavy -> runs through the circuit restored,
    #    then deleting blue STILL preserves True via titanium!
    mem.upsert_fact_str("Ent_00412", "is titanium", 0)
    assert mem.query_str("Ent_00412", "runs through the circuit", 0).verdict == "True"
    mem.delete_fact_str("Ent_00412", "is blue")
    assert mem.query_str("Ent_00412", "runs through the circuit", 0).verdict == "True"

    # 7. Rule retraction cascades immediately
    assert mem.retract_rule(r3) is True
    assert mem.query_str("Ent_00412", "runs through the circuit", 0).verdict == "Unknown"

    # 8. Exact Time-Travel rollback restores pre-edit 4-hop state!
    undone = mem.rollback(rev_before_edits)
    assert undone >= 4
    assert mem.query_str("Ent_00412", "runs through the circuit", 0).verdict == "True"
    assert mem.query_str("Ent_00412", "is titanium", 0).verdict == "Unknown"
    assert mem.memory_bytes() < 30_000_000, f"Unexpectedly large 10K memory footprint: {mem.memory_bytes()}"


def test_brick_b_neural_ired_csp_equivariance_ood_and_memory_bridge() -> None:
    """Brick B: size-invariant NeuralEnergyCSPPlanner gradients + OOD sizes + Brick V Memory -> CSP bridge."""
    from ebt_jepa import (
        EditableVSAMemory,
        NeuralEnergyCSPPlanner,
        WeightedCSPInstance,
        derive_forbidden_mask_from_memory,
        evaluate_csp_batch_probs,
        generate_weighted_csp,
        solve_csp_physics_ired,
    )

    planner = NeuralEnergyCSPPlanner(d_hid=64, n_init_layers=3, d_step=48)
    # 1. Size-invariant differentiable unroll on N=8 and OOD N=20 with finite gradients
    inst8 = generate_weighted_csp(8, n_slots=4, avg_hard_deg=5.0, seed=11)
    out8 = planner.forward_unroll(
        inst8.A_hard.unsqueeze(0),
        inst8.A_aff.unsqueeze(0),
        inst8.M_forb.unsqueeze(0),
        inst8.U.unsqueeze(0),
        n_replicas=4,
        n_steps=8,
    )
    eh, es = evaluate_csp_batch_probs(
        out8["P_final"],
        inst8.A_hard.unsqueeze(0).unsqueeze(1),
        inst8.A_aff.unsqueeze(0).unsqueeze(1),
        inst8.M_forb.unsqueeze(0).unsqueeze(1),
        inst8.U.unsqueeze(0).unsqueeze(1),
    )
    loss = (16.0 * eh + es).mean()
    loss.backward()
    assert torch.isfinite(loss)
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in planner.parameters())

    inst20 = generate_weighted_csp(20, n_slots=4, avg_hard_deg=7.5, seed=22)
    sol20 = solve_csp_physics_ired(inst20, n_replicas=24, n_steps=32, polish_passes=2, device="cpu")
    assert sol20.feasible and sol20.hard_violations == 0, sol20

    # 2. Unified Brick V (EditableVSAMemory) -> Brick B (CSP Planner) live belief revision bridge
    mem = EditableVSAMemory(d_emb=128, d_freq=128, device="cpu")
    mem.upsert_fact_str("Task-0", "is high voltage", 0)
    mem.insert_rule_str([("X", "is high voltage", 0)], ("X", "is banned from slot zero", 0))
    nodes = ["Task-0", "Task-1", "Task-2", "Task-3"]
    forb_preds = ["is banned from slot zero", "is banned from slot one", "is banned from slot two", "is banned from slot three"]

    U = torch.tensor(
        [
            [0.01, 1.50, 2.00, 2.00],  # Task-0 strongly prefers slot 0!
            [2.00, 0.01, 2.00, 2.00],
            [2.00, 2.00, 0.01, 2.00],
            [2.00, 2.00, 2.00, 0.01],
        ],
        dtype=torch.float32,
    )
    A_hard = torch.zeros((4, 4))
    A_aff = torch.zeros((4, 4))

    m_forb_1 = derive_forbidden_mask_from_memory(mem, nodes, forb_preds)
    assert float(m_forb_1[0, 0].item()) == 1.0 and float(m_forb_1.sum().item()) == 1.0
    sol1 = solve_csp_physics_ired(WeightedCSPInstance(A_hard, A_aff, m_forb_1, U), n_replicas=16, n_steps=24, device="cpu")
    assert sol1.feasible and sol1.assignment[0] != 0, sol1

    # Live belief revision in Brick V memory removes the ban -> Brick B immediately assigns Task-0 to slot 0!
    mem.upsert_fact_str("Task-0", "is high voltage", 1)
    m_forb_2 = derive_forbidden_mask_from_memory(mem, nodes, forb_preds)
    assert float(m_forb_2.sum().item()) == 0.0
    sol2 = solve_csp_physics_ired(WeightedCSPInstance(A_hard, A_aff, m_forb_2, U), n_replicas=16, n_steps=24, device="cpu")
    assert sol2.feasible and sol2.assignment[0] == 0 and sol2.soft_cost < sol1.soft_cost, (sol1, sol2)


def test_phase14_unified_zero_llm_core_end_to_end() -> None:
    """Phase 14 UnifiedCognitiveCore: stitches Bricks 1 + V + B with multi-hop deduction, live edit, and rollback."""
    from ebt_jepa import ByteSpanVSAEncoder, NeuralEnergyCSPPlanner, UnifiedCognitiveCore, generate_weighted_csp

    core = UnifiedCognitiveCore(ByteSpanVSAEncoder(), NeuralEnergyCSPPlanner(), device="cpu")
    assert 16_000_000 <= core.total_params <= 17_000_000

    # Populate 2-hop policy rules in Brick V memory (vector interface, zero checkpoint dependency on CI)
    core.memory.upsert_fact_str("Task-00", "is legacy", 0)
    core.memory.upsert_fact_str("Task-01", "is volatile", 0)
    core.memory.insert_rule_str([("X", "is legacy", 0)], ("X", "is fragile", 0))
    core.memory.insert_rule_str([("X", "is fragile", 0)], ("X", "is alpha-banned", 0))
    core.memory.insert_rule_str([("X", "is volatile", 0)], ("X", "is unstable", 0))
    core.memory.insert_rule_str([("X", "is unstable", 0)], ("X", "is beta-banned", 0))

    nodes = [f"Task-{i:02d}" for i in range(8)]
    slot_preds = ["is alpha-banned", "is beta-banned", "is gamma-banned", "is delta-banned"]
    inst = generate_weighted_csp(8, avg_hard_deg=3.5, avg_aff_deg=4.0, forb_prob=0.0, cap_slack=1.15, seed=101)
    inst.node_names = nodes

    snap = core.snapshot()
    r1 = core.plan_schedule(inst, slot_ban_predicates=slot_preds, node_names=nodes, n_replicas=24, n_steps=32, use_text_encoder=False)
    assert r1.feasible and r1.hard_violations <= 1e-4, r1
    assert r1.deduced_forbidden_mask[0, 0].item() == 1.0 and r1.deduced_forbidden_mask[1, 1].item() == 1.0
    assert r1.assignment[0] != 0 and r1.assignment[1] != 1
    assert all(len(c.proof_steps) == 2 for c in r1.deduced_constraints)

    # Live counterfactual edit: unban Task-00, ban Task-02 from slot 0
    core.memory.upsert_fact_str("Task-00", "is legacy", 1)
    core.memory.upsert_fact_str("Task-02", "is legacy", 0)
    r2 = core.plan_schedule(inst, slot_ban_predicates=slot_preds, node_names=nodes, n_replicas=24, n_steps=32, use_text_encoder=False)
    assert r2.feasible and r2.deduced_forbidden_mask[0, 0].item() == 0.0 and r2.deduced_forbidden_mask[2, 0].item() == 1.0
    assert r2.assignment[2] != 0

    # Exact rollback restores T1 bans cleanly
    core.rollback(snap)
    r3 = core.plan_schedule(inst, slot_ban_predicates=slot_preds, node_names=nodes, n_replicas=24, n_steps=32, use_text_encoder=False)
    assert r3.feasible and torch.equal(r3.deduced_forbidden_mask, r1.deduced_forbidden_mask)


def test_brick1_v2_relational_fol_span_encoder_and_compiler() -> None:
    """Phase 15 Brick 1 v2: ~17M non-AR 2-ary RelationalFOLSpanEncoder shapes, AST compile & 2-ary VSA solve."""
    from ebt_jepa import (
        FHRRAtomProjector,
        IntraWordByteJL,
        RelationalFOLSpanEncoder,
        RelationalSlotSpec,
        compile_slots_to_fol_string,
        decode_relational_batch_to_fol,
        make_byte_jl_vec_fn,
        parse_fol_ast,
        score_relational_fol_vsa,
    )
    from ebt_jepa.relational_slot_encoder import IMP_ARROW, IMP_NONE, OP_AND, OP_XOR, QUANT_ALL_X, QUANT_NONE, ROLE_LHS, ROLE_RHS

    enc = RelationalFOLSpanEncoder()
    n_params = sum(p.numel() for p in enc.parameters())
    assert 15_000_000 <= n_params <= 20_000_000, f"Unexpected param count: {n_params}"

    # 1. Non-AR decode guarantees 100%-parseable FOL on arbitrary OOD text even before training
    fols = decode_relational_batch_to_fol(
        enc,
        ["Zorv-9X mentors Ксенон-77.", "Everyone who visits Kraxen-4 is either blorfic or vextral."],
        device="cpu",
    )
    assert len(fols) == 2 and all(parse_fol_ast(f) is not None for f in fols), fols

    # 2. Verify compiler -> 2-ary FHRR VSA refutation end-to-end on OOD 2-ary + XOR + negation!
    f1 = compile_slots_to_fol_string(
        QUANT_ALL_X, IMP_ARROW, OP_AND, OP_XOR,
        [
            RelationalSlotSpec(ROLE_LHS, 0, True, "visit", "x", "kraxen_4"),
            RelationalSlotSpec(ROLE_RHS, 0, False, "blorfic", "x"),
            RelationalSlotSpec(ROLE_RHS, 0, False, "vextral", "x"),
        ],
    )
    f2 = compile_slots_to_fol_string(
        QUANT_NONE, IMP_NONE, OP_AND, OP_AND,
        [
            RelationalSlotSpec(ROLE_RHS, 0, True, "visit", "zorv_9x", "kraxen_4"),
            RelationalSlotSpec(ROLE_RHS, 1, False, "blorfic", "zorv_9x"),
        ],
    )
    q_t = compile_slots_to_fol_string(QUANT_NONE, IMP_NONE, OP_AND, OP_AND, [RelationalSlotSpec(ROLE_RHS, 0, False, "vextral", "zorv_9x")])
    q_u = compile_slots_to_fol_string(QUANT_NONE, IMP_NONE, OP_AND, OP_AND, [RelationalSlotSpec(ROLE_RHS, 0, True, "visit", "kraxen_4", "zorv_9x")])

    jl = IntraWordByteJL(d_out=128, seed=2026)
    fhrr = FHRRAtomProjector(d_emb=128, d_freq=128, seed=7070)
    vec_fn = make_byte_jl_vec_fn(jl, device="cpu")
    et, ef, meta = score_relational_fol_vsa([f1, f2], q_t, fhrr, vec_fn)
    assert meta["parse_ok"] and et <= -9.50 and ef > -5.0, (et, ef, meta)
    # Role-swap query Visit(kraxen_4, zorv_9x) must stay Unknown!
    et2, ef2, _ = score_relational_fol_vsa([f1, f2], q_u, fhrr, vec_fn)
    assert et2 > -5.0 and ef2 > -5.0, (et2, ef2)


def test_phase16_whole_story_fol_encoder_and_clustering() -> None:
    """Phase 16: Schema v2 compiler (arity<=3, nested sub-clauses), average-linkage coref clustering, and WholeStoryFOLEncoder."""
    from ebt_jepa import (
        FHRRAtomProjector,
        IntraWordByteJL,
        StorySlotSpec,
        WholeStoryFOLEncoder,
        cluster_mentions_avg_linkage,
        compile_story_slots_to_fol,
        decode_whole_story_to_fol,
        make_byte_jl_vec_fn,
        parse_fol_ast,
        score_relational_fol_vsa,
    )
    from ebt_jepa.whole_story_fol_encoder import (
        ORTHO_CONST_SYMS,
        ORTHO_PRED_SYMS,
        WS_IMP_ARROW,
        WS_IMP_NONE,
        WS_OP_AND,
        WS_OP_NOT_XOR,
        WS_OP_OR,
        WS_QUANT_ALL_X,
        WS_QUANT_NONE,
        WS_ROLE_LHS_MAIN,
        WS_ROLE_LHS_SUB,
        WS_ROLE_RHS_MAIN,
        WS_ROLE_RHS_SUB,
    )

    # 1. Orthogonal canonical symbol table must have zero prefix-collision risk in IntraWordByteJL
    jl = IntraWordByteJL(d_out=128, seed=2026)
    vp = jl.encode_strings(list(ORTHO_PRED_SYMS), "cpu")
    vc = jl.encode_strings(list(ORTHO_CONST_SYMS), "cpu")
    sp = vp @ vp.T
    sp.fill_diagonal_(-1.0)
    sc = vc @ vc.T
    sc.fill_diagonal_(-1.0)
    assert float(sp.max().item()) < 0.65 and float(sc.max().item()) < 0.65

    # 2. Schema v2 compiler: nested LHS subgroup + arity=3 + VSA deduction end-to-end
    f_rule = compile_story_slots_to_fol(
        WS_QUANT_ALL_X, WS_IMP_ARROW, WS_OP_AND, WS_OP_AND, WS_OP_OR, WS_OP_AND,
        [
            StorySlotSpec(WS_ROLE_LHS_MAIN, 0, 2, "Alpha", "x", "kestrel"),
            StorySlotSpec(WS_ROLE_LHS_SUB, 0, 1, "Bravo", "x"),
            StorySlotSpec(WS_ROLE_LHS_SUB, 0, 1, "Delta", "x"),
            StorySlotSpec(WS_ROLE_RHS_MAIN, 0, 3, "Foxtrot", "x", "badger", "falcon"),
        ],
    )
    f_fact = compile_story_slots_to_fol(
        WS_QUANT_NONE, WS_IMP_NONE, WS_OP_AND, WS_OP_AND, WS_OP_AND, WS_OP_NOT_XOR,
        [
            StorySlotSpec(WS_ROLE_RHS_MAIN, 0, 2, "Alpha", "otter", "kestrel"),
            StorySlotSpec(WS_ROLE_RHS_MAIN, 0, 1, "Delta", "otter"),
        ],
    )
    f_goal = compile_story_slots_to_fol(
        WS_QUANT_NONE, WS_IMP_NONE, WS_OP_AND, WS_OP_AND, WS_OP_AND, WS_OP_AND,
        [StorySlotSpec(WS_ROLE_RHS_MAIN, 0, 3, "Foxtrot", "otter", "badger", "falcon")],
    )
    assert all(parse_fol_ast(f) is not None for f in (f_rule, f_fact, f_goal)), (f_rule, f_fact, f_goal)
    fhrr = FHRRAtomProjector(d_emb=128, d_freq=128, seed=7070)
    vec_fn = make_byte_jl_vec_fn(jl, device="cpu")
    et, ef, meta = score_relational_fol_vsa([f_rule, f_fact], f_goal, fhrr, vec_fn)
    assert meta["parse_ok"] and et <= -9.50 and ef > -5.0, (et, ef, meta)

    # 3. Average-linkage clustering must separate 2 cliques cleanly even with 1 noisy bridge
    probs = torch.tensor([
        [1.0, 0.92, 0.08, 0.05],
        [0.92, 1.0, 0.62, 0.05],  # noisy bridge 0.62 between node 1 and node 2!
        [0.08, 0.62, 1.0, 0.94],
        [0.05, 0.05, 0.94, 1.0],
    ])
    cids = cluster_mentions_avg_linkage(probs, threshold=0.55)
    assert cids[0] == cids[1] and cids[2] == cids[3] and cids[0] != cids[2], cids

    # 4. WholeStoryFOLEncoder (tiny_test backbone) end-to-end 0-token decode -> parseable FOL
    class _StubTok:
        cls_token_id = 1
        sep_token_id = 2
        pad_token_id = 0

        def __call__(self, words, is_split_into_words=True, add_special_tokens=False):
            ids = [10 + (sum(ord(c) for c in w) % 200) for w in words]
            wids = list(range(len(words)))
            return type("Enc", (dict,), {"word_ids": lambda self: wids})({"input_ids": ids})

    enc = WholeStoryFOLEncoder(backbone_name="tiny_test", d_dec=64, n_dec_layers=1, n_dec_heads=4, d_coref=64)
    fols, meta_dec = decode_whole_story_to_fol(
        enc,
        _StubTok(),
        ["All eels are fish.", "No fish are plants.", "Eels are not plants."],
        device="cpu",
        use_bf16=False,
    )
    assert len(fols) == 3 and all(parse_fol_ast(f) is not None for f in fols), fols
    assert meta_dec["n_pred_mentions"] >= 3


def test_phase16b_dual_process_vsa_and_system1_routing() -> None:
    """Phase 16B: System1LatentEnergy Boltzmann energies + DualProcessVSACore epistemic S2 -> S1 escalation."""
    from ebt_jepa import DualProcessThresholds, DualProcessVSACore, System1LatentEnergy, WholeStoryFOLEncoder

    class _StubPairTok:
        cls_token_id = 1
        sep_token_id = 2
        pad_token_id = 0

        def __call__(self, a, b=None, **kwargs):
            if kwargs.get("is_split_into_words"):
                ids = [10 + (sum(ord(c) for c in w) % 200) for w in a]
                wids = list(range(len(a)))
                return type("Enc", (dict,), {"word_ids": lambda self: wids})({"input_ids": ids})
            toks = [1] + [10 + (sum(ord(c) for c in w) % 200) for w in (a + " " + (b or "")).split()[:40]] + [2]
            return {
                "input_ids": torch.tensor([toks], dtype=torch.long),
                "attention_mask": torch.ones((1, len(toks)), dtype=torch.long),
            }

    tok = _StubPairTok()
    s1 = System1LatentEnergy(backbone_name="tiny_test", d_hidden=64, dropout=0.0).eval()
    ws = WholeStoryFOLEncoder(backbone_name="tiny_test", d_dec=64, n_dec_layers=1, n_dec_heads=4, d_coref=64).eval()

    # Untrained System 2 has low parse_conf -> must cleanly escalate to System 1 in dual mode!
    core = DualProcessVSACore(
        system1=s1, s1_tokenizer=tok, whole_story=ws, ws_tokenizer=tok,
        thresholds=DualProcessThresholds(tau_ws_conf=0.92), device="cpu",
    )
    r_s1 = core.solve(["All eels are fish.", "No fish are plants."], "Eels are not plants.", mode="system1_only")
    r_s2 = core.solve(["All eels are fish.", "No fish are plants."], "Eels are not plants.", mode="system2_only")
    r_du = core.solve(["All eels are fish.", "No fish are plants."], "Eels are not plants.", mode="dual")
    assert r_s1.answer in ("True", "False", "Unknown") and abs(sum(r_s1.s1_probs) - 1.0) < 1e-3
    assert r_s2.answer == "Unknown" and r_s2.route == "S2_Abstain_Unknown"
    assert r_du.route == "S1_LatentEnergy_Fallback" and r_du.answer == r_s1.answer


def test_cli_demo_json_smoke() -> None:
    """CLI `solve.py --demo --json` must exit 0 and return True, False, Unknown with non-empty proofs."""
    proc = subprocess.run(
        [sys.executable, "-X", "utf8", str(ROOT / "solve.py"), "--demo", "--json", "--device", "cpu"],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=True,
        timeout=60,
    )
    rows = json.loads(proc.stdout)
    assert [r["answer"] for r in rows] == ["True", "False", "Unknown"], rows
    assert all(r["backend"] == "cosine_fc" for r in rows), rows
    assert len(rows[0]["proof"]) == 2 and len(rows[1]["proof"]) == 2, rows
