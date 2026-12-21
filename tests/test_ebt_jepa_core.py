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
    torch.manual_seed(42)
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
    sol20 = solve_csp_physics_ired(inst20, n_replicas=24, n_steps=32, polish_passes=2, device="cpu", seed=42)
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
    sol1 = solve_csp_physics_ired(WeightedCSPInstance(A_hard, A_aff, m_forb_1, U), n_replicas=16, n_steps=24, device="cpu", seed=42)
    assert sol1.feasible and sol1.assignment[0] != 0, sol1

    # Live belief revision in Brick V memory removes the ban -> Brick B immediately assigns Task-0 to slot 0!
    mem.upsert_fact_str("Task-0", "is high voltage", 1)
    m_forb_2 = derive_forbidden_mask_from_memory(mem, nodes, forb_preds)
    assert float(m_forb_2.sum().item()) == 0.0
    sol2 = solve_csp_physics_ired(WeightedCSPInstance(A_hard, A_aff, m_forb_2, U), n_replicas=16, n_steps=24, device="cpu", seed=42)
    assert sol2.feasible and sol2.assignment[0] == 0 and sol2.soft_cost < sol1.soft_cost, (sol1, sol2)


def test_phase14_unified_zero_llm_core_end_to_end() -> None:
    """Phase 14 UnifiedCognitiveCore: stitches Bricks 1 + V + B with multi-hop deduction, live edit, and rollback."""
    from ebt_jepa import ByteSpanVSAEncoder, NeuralEnergyCSPPlanner, UnifiedCognitiveCore, generate_weighted_csp

    core = UnifiedCognitiveCore(ByteSpanVSAEncoder(), NeuralEnergyCSPPlanner(), device="cpu")
    torch.manual_seed(42)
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


def test_fol_skolem_soundness_and_unicode_neq_parser() -> None:
    """Regression: parameterized Skolemization, != parsing, trailing junk rejection, Cyrillic preservation, and exact mode."""
    from ebt_jepa.relational_fol import FolLit, compile_fol_clauses, parse_fol_ast

    # 1. `!=` -> negated equality atom
    neq = parse_fol_ast("a != b")
    assert neq == FolLit("__eq__", ("a", "b"), pol=1), neq

    # 2. Trailing junk must be rejected
    assert parse_fol_ast("P(a) garbage") is None

    # 3. Cyrillic identifiers must be preserved verbatim (predicate names are lowercased by parser)
    cyr = parse_fol_ast("Mentors(zorv_9x, ксенон_77)")
    assert isinstance(cyr, FolLit) and cyr.pred == "mentors" and cyr.args == ("zorv_9x", "ксенон_77") and cyr.pol == 0, cyr

    # 4. Quantifier-order soundness in both `soft_vsa` and `exact` modes
    jl = IntraWordByteJL(d_out=128, seed=2026)
    fhrr = FHRRAtomProjector(d_emb=128, d_freq=128, seed=7070)
    vec_fn = make_byte_jl_vec_fn(jl, device="cpu")

    for mode in ("soft_vsa", "exact"):
        et_bad, ef_bad, m_bad = score_relational_fol_vsa(
            ["∀x ∃y Loves(x, y)", "P(a)", "P(b)"],
            "∃y ∀x Loves(x, y)",
            fhrr,
            vec_fn,
            mode=mode,
        )
        assert m_bad["parse_ok"] and not m_bad["base_inconsistent"], (mode, m_bad)
        assert et_bad > -5.0 and ef_bad > -5.0, (mode, et_bad, ef_bad)

        et_ok, ef_ok, m_ok = score_relational_fol_vsa(
            ["∃y ∀x Loves(x, y)", "P(a)", "P(b)"],
            "∀x ∃y Loves(x, y)",
            fhrr,
            vec_fn,
            mode=mode,
        )
        assert m_ok["parse_ok"] and not m_ok["base_inconsistent"], (mode, m_ok)
        assert et_ok <= -9.50 and ef_ok > -5.0, (mode, et_ok, ef_ok)

        # Cyrillic entity round-trip & role-swap rejection
        et_c, ef_c, _ = score_relational_fol_vsa([cyr_s := "Mentors(zorv_9x, ксенон_77)"], cyr_s, fhrr, vec_fn, mode=mode)
        et_sw, ef_sw, _ = score_relational_fol_vsa([cyr_s], "Mentors(ксенон_77, zorv_9x)", fhrr, vec_fn, mode=mode)
        assert et_c <= -9.50 and ef_c > -5.0, (mode, et_c, ef_c)
        assert et_sw > -5.0 and ef_sw > -5.0, (mode, et_sw, ef_sw)

    # 5. Real entities must not be evicted by Skolem constants when `max_entities` is tight
    _ax, _rl, _dj, ent_list = compile_fol_clauses(
        ["∃x A(x)", "∃x B(x)", "∃x C(x)", "∃x D(x)", "Q(alpha)", "Q(beta)"],
        max_entities=4,
    )
    assert "alpha" in ent_list and "beta" in ent_list, ent_list


def test_disjunctive_consistency_guard_order_and_clean_traces() -> None:
    """Regression: base inconsistency guard runs before unit propagation; non-Horn wins clear stale Horn traces."""
    # 1. Falsified disjunction on inconsistent base (1 and 3 are negations) must trigger base_inconsistent_guard
    res_guard = solve_disjunctive_cosine_fc(
        HornProblem([1, 3], [], 0),
        torch.eye(4),
        disjunctions=[(0, 2)],
        neg_map={0: 1, 1: 0, 2: 3, 3: 2},
    )
    assert res_guard["method"] == "base_inconsistent_guard", res_guard

    # 2. Non-Horn wins with unrelated Horn rule (0 => 2) in base theory must NOT leak base Horn steps/depth
    # Indices: 0/1 = A/¬A, 2/3 = B/¬B, 4/5 = X/¬X, 6/7 = Y/¬Y, 8/9 = G/¬G
    Z = torch.eye(10)
    neg_map = {0: 1, 1: 0, 2: 3, 3: 2, 4: 5, 5: 4, 6: 7, 7: 6, 8: 9, 9: 8}

    res_up = solve_disjunctive_cosine_fc(
        HornProblem([0, 5], [(0, 0, 2)], 8),
        Z,
        disjunctions=[(4, 8)],
        neg_map=neg_map,
    )
    assert res_up["method"] == "unit_propagation", res_up
    assert res_up["steps"] == [] and res_up["depth"] == 0, res_up

    res_split = solve_disjunctive_cosine_fc(
        HornProblem([0], [(0, 0, 2), (4, 4, 8), (6, 6, 8)], 8),
        Z,
        disjunctions=[(4, 6)],
        neg_map=neg_map,
    )
    assert res_split["method"] == "disj_case_split", res_split
    assert res_split["steps"] == [] and res_split["depth"] == 0, res_split

    res_red = solve_disjunctive_cosine_fc(
        HornProblem([0], [(0, 0, 2), (9, 9, 4), (9, 9, 5)], 8),
        Z,
        disjunctions=[],
        neg_map=neg_map,
    )
    assert res_red["method"] == "reductio", res_red
    assert res_red["steps"] == [] and res_red["depth"] == 0, res_red


def test_grounding_double_negation_cannot_and_dup_premise() -> None:
    """Regression: double negation flips polarity, 'cannot' strips cleanly, duplicate premises A;A=>B stay intact."""
    from ebt_jepa.grounding import TRUE_ATOM, parse_atom

    a_dbl = parse_atom("Erin | is not cold | -")
    assert a_dbl is not None and a_dbl[2] == 0 and "not" not in a_dbl[1], a_dbl

    a_cannot = parse_atom("bird | cannot fly | +")
    assert a_cannot is not None and a_cannot[2] == 1 and "cannot" not in a_cannot[1], a_cannot
    assert a_cannot[1] == "fly", a_cannot

    rf, rr = parse_canonical_lines(
        """
        FACT: Erin | is cold | +
        RULE: Erin | is cold | + ; Erin | is cold | + => Erin | is blue | +
        """
    )
    qa, _ = parse_canonical_lines("QUERY: Erin | is blue | +")
    ep = ground_episode(rf, rr, qa[0])
    assert len(ep["rules"]) == 1, ep
    assert ep["rules"][0][0] == ("erin", "is cold", 0) and ep["rules"][0][1] == TRUE_ATOM, ep["rules"]
    assert verify_symbolic_tfu(ep) == "True"


def test_vsa_memory_lean_ram_rule_retract_and_compact() -> None:
    """Regression: _Z_fhrr removed (<=12 MB @ 10K), rule retract without replacement, empty premises rejected, compact()."""
    import pytest
    from ebt_jepa import EditableVSAMemory

    mem10k = EditableVSAMemory(d_emb=128, d_freq=128, device="cpu")
    n_dist = 10_000
    e_s = mem10k.jl.encode_strings([f"ent_{i:05d}" for i in range(n_dist)], "cpu")
    e_p = mem10k.jl.encode_strings(["is blue" if i % 2 == 0 else "is cold" for i in range(n_dist)], "cpu")
    mem10k.batch_insert_facts_vec(e_s, e_p, torch.zeros(n_dist, dtype=torch.long), revise=False)
    assert mem10k.memory_bytes() <= 12 * 1024 * 1024, f"Expected <=12 MB at 10K facts, got {mem10k.memory_bytes()}"

    mem = EditableVSAMemory(d_emb=128, d_freq=128, device="cpu")
    ea = mem.jl.encode_strings(["is alpha"], "cpu")[0]
    eb = mem.jl.encode_strings(["is beta"], "cpu")[0]
    ec = mem.jl.encode_strings(["is gamma"], "cpu")[0]

    # Empty premises must raise ValueError
    with pytest.raises(ValueError):
        mem.insert_rule_vec([], (True, None, ec, 0))

    # [A, A] => C must NOT retract [A, B] => C
    mem.insert_rule_vec([(True, None, ea, 0), (True, None, eb, 0)], (True, None, ec, 0))
    assert mem.retract_rule_vec([(True, None, ea, 0), (True, None, ea, 0)], (True, None, ec, 0)) == []
    assert mem.n_active_rules == 1

    mem.insert_rule_vec([(True, None, ea, 0), (True, None, ea, 0)], (True, None, ec, 0))
    assert mem.n_active_rules == 2
    retracted = mem.retract_rule_vec([(True, None, ea, 0), (True, None, ea, 0)], (True, None, ec, 0))
    assert len(retracted) == 1 and mem.n_active_rules == 1

    mem.upsert_fact_str("Tom", "is alpha", 0)
    mem.upsert_fact_str("Tom", "is beta", 0)
    mem.upsert_fact_str("Sam", "is alpha", 0)
    assert mem.query_str("Tom", "is gamma", 0).verdict == "True"
    assert mem.query_str("Sam", "is gamma", 0).verdict == "Unknown"

    # compact() removes fact & rule tombstones and preserves active state
    mem.upsert_fact_str("Del1", "is alpha", 0)
    mem.upsert_fact_str("Del2", "is beta", 0)
    mem.delete_fact_str("Del1", "is alpha")
    mem.delete_fact_str("Del2", "is beta")
    removed = mem.compact()
    assert removed >= 3, removed
    assert mem.n_active_facts == 3 and mem.n_active_rules == 1
    assert mem.query_str("Tom", "is gamma", 0).verdict == "True"
    assert mem.query_str("Sam", "is gamma", 0).verdict == "Unknown"


def test_dual_process_single_forward_pass_and_all_routes(monkeypatch) -> None:
    """Regression: strictly 1 forward call per S2 encoder, all routing branches, and System1 alias identity."""
    import torch.nn as nn
    from ebt_jepa import (
        DualProcessThresholds,
        DualProcessVSACore,
        System1LatentEnergy,
        System1NLIClassifier,
    )
    from ebt_jepa.relational_slot_encoder import (
        ARG1_SPAN,
        ARG2_NONE,
        IMP_NONE,
        N_ARG1_MODE,
        N_ARG2_MODE,
        N_IMP,
        N_LHS_OP,
        N_QUANT,
        N_REL_SLOTS,
        N_RHS_OP,
        N_ROLE,
        OP_AND,
        QUANT_NONE,
        ROLE_INACTIVE,
        ROLE_RHS,
    )
    from ebt_jepa.slot_encoder import N_SLOTS, SUBJ_SPAN

    assert System1LatentEnergy is System1NLIClassifier

    class _MockRelEnc(nn.Module):
        max_words = 96
        n_slots = N_REL_SLOTS

        def __init__(self, high_conf: bool):
            super().__init__()
            self.high_conf = high_conf
            self.dummy = nn.Parameter(torch.zeros(1))

        def forward(self, byte_ids: torch.Tensor, word_mask: torch.Tensor) -> dict[str, torch.Tensor]:
            B, L, _ = byte_ids.shape
            hi = 12.0 if self.high_conf else 0.0
            q = torch.zeros((B, N_QUANT))
            q[:, QUANT_NONE] = hi
            imp = torch.zeros((B, N_IMP))
            imp[:, IMP_NONE] = hi
            l_op = torch.zeros((B, N_LHS_OP))
            l_op[:, OP_AND] = hi
            r_op = torch.zeros((B, N_RHS_OP))
            r_op[:, OP_AND] = hi
            role = torch.zeros((B, N_REL_SLOTS, N_ROLE))
            role[:, :, ROLE_INACTIVE] = hi
            if self.high_conf:
                role[:, 0, ROLE_INACTIVE] = 0.0
                role[:, 0, ROLE_RHS] = hi
            pol = torch.full((B, N_REL_SLOTS), -hi)
            ar = torch.full((B, N_REL_SLOTS), -hi)
            a1m = torch.zeros((B, N_REL_SLOTS, N_ARG1_MODE))
            a1m[:, :, ARG1_SPAN] = hi
            a2m = torch.zeros((B, N_REL_SLOTS, N_ARG2_MODE))
            a2m[:, :, ARG2_NONE] = hi
            pred_l = torch.full((B, N_REL_SLOTS, L), -5.0)
            arg1_l = torch.full((B, N_REL_SLOTS, L), -5.0)
            arg2_l = torch.full((B, N_REL_SLOTS, L), -5.0)
            pred_l[:, 0, min(1, L - 1)] = 5.0
            arg1_l[:, 0, 0] = 5.0
            return {
                "quant_logits": q,
                "imp_logits": imp,
                "lhs_op_logits": l_op,
                "rhs_op_logits": r_op,
                "slot_role_logits": role,
                "slot_pol_logits": pol,
                "slot_arity_logits": ar,
                "arg1_mode_logits": a1m,
                "arg2_mode_logits": a2m,
                "pred_logits": pred_l,
                "arg1_logits": arg1_l,
                "arg2_logits": arg2_l,
            }

    class _MockHornEnc(nn.Module):
        max_words = 64

        def __init__(self, mode: str):
            super().__init__()
            self.mode = mode  # "complete" | "proved" | "low"
            self.dummy = nn.Parameter(torch.zeros(1))

        def forward(self, byte_ids: torch.Tensor, word_mask: torch.Tensor) -> dict[str, torch.Tensor]:
            B, L, _ = byte_ids.shape
            if self.mode == "complete":
                sr = torch.full((B,), -10.0)
                sa = torch.full((B, N_SLOTS), -10.0)
                sa[:, 0] = 10.0
                sm = torch.full((B, N_SLOTS, 3), -10.0)
                sm[:, :, SUBJ_SPAN] = 10.0
                sp = torch.full((B, N_SLOTS), -10.0)
            elif self.mode == "proved":
                # High mean confidence, low weak_conf on one inactive slot so S2_Horn_Proved fires!
                sr = torch.full((B,), -10.0)
                sa = torch.full((B, N_SLOTS), -10.0)
                sa[:, 0] = 10.0
                sa[0, 3] = -0.2  # drops min conf below tau_horn_complete while mean stays high!
                sm = torch.full((B, N_SLOTS, 3), -10.0)
                sm[:, :, SUBJ_SPAN] = 10.0
                sp = torch.full((B, N_SLOTS), -10.0)
            else:
                sr = torch.zeros((B,))
                sa = torch.zeros((B, N_SLOTS))
                sm = torch.zeros((B, N_SLOTS, 3))
                sp = torch.zeros((B, N_SLOTS))
            subj_l = torch.full((B, N_SLOTS, L), -5.0)
            pred_l = torch.full((B, N_SLOTS, L), -5.0)
            subj_l[:, 0, 0] = 5.0
            pred_l[:, 0, min(1, L - 1)] = 5.0
            return {
                "sent_rule_logits": sr,
                "slot_active_logits": sa,
                "slot_subj_mode_logits": sm,
                "slot_pol_logits": sp,
                "subj_logits": subj_l,
                "pred_logits": pred_l,
            }

    class _StubTok:
        cls_token_id = 1
        sep_token_id = 2
        pad_token_id = 0

        def __call__(self, a, b=None, **kwargs):
            toks = [1] + [10 + (sum(ord(c) for c in w) % 200) for w in (a + " " + (b or "")).split()[:40]] + [2]
            return {
                "input_ids": torch.tensor([toks], dtype=torch.long),
                "attention_mask": torch.ones((1, len(toks)), dtype=torch.long),
            }

    def _hook(counter: dict[str, int], key: str):
        def _fn(_mod, _inp, _out):
            counter[key] += 1
        return _fn

    s1 = System1NLIClassifier(backbone_name="tiny_test", d_hidden=64, dropout=0.0).eval()
    tok = _StubTok()
    thr = DualProcessThresholds(
        tau_rel_complete=0.90,
        tau_horn_complete=0.90,
        tau_horn_conf=0.80,
        tau_ws_conf=0.90,
    )

    # 1. S2_RelFOL_Complete (1 call to brick1_rel)
    counts = {"rel": 0, "horn": 0}
    m_rel = _MockRelEnc(high_conf=True)
    m_horn = _MockHornEnc("low")
    m_rel.register_forward_hook(_hook(counts, "rel"))
    m_horn.register_forward_hook(_hook(counts, "horn"))
    core = DualProcessVSACore(system1=s1, s1_tokenizer=tok, brick1_rel=m_rel, brick1_horn=m_horn, thresholds=thr, device="cpu")
    r_rel = core.solve(["Alice tall."], "Alice tall.", mode="dual")
    assert r_rel.route == "S2_RelFOL_Complete" and r_rel.answer == "True", r_rel
    assert counts["rel"] == 1 and counts["horn"] == 0, counts

    # 2. S2_Horn_Complete (1 call to rel, 1 call to horn)
    counts = {"rel": 0, "horn": 0}
    m_rel = _MockRelEnc(high_conf=False)
    m_horn = _MockHornEnc("complete")
    m_rel.register_forward_hook(_hook(counts, "rel"))
    m_horn.register_forward_hook(_hook(counts, "horn"))
    core = DualProcessVSACore(system1=s1, s1_tokenizer=tok, brick1_rel=m_rel, brick1_horn=m_horn, thresholds=thr, device="cpu")
    r_hc = core.solve(["Alice tall."], "Alice tall.", mode="dual")
    assert r_hc.route == "S2_Horn_Complete" and r_hc.answer == "True", r_hc
    assert counts["rel"] == 1 and counts["horn"] == 1, counts

    # 3. S2_Horn_Proved (1 call to rel, 1 call to horn)
    counts = {"rel": 0, "horn": 0}
    m_rel = _MockRelEnc(high_conf=False)
    m_horn = _MockHornEnc("proved")
    m_rel.register_forward_hook(_hook(counts, "rel"))
    m_horn.register_forward_hook(_hook(counts, "horn"))
    core = DualProcessVSACore(system1=s1, s1_tokenizer=tok, brick1_rel=m_rel, brick1_horn=m_horn, thresholds=thr, device="cpu")
    r_hp = core.solve(["Alice tall."], "Alice tall.", mode="dual")
    assert r_hp.route == "S2_Horn_Proved" and r_hp.answer == "True", r_hp
    assert counts["rel"] == 1 and counts["horn"] == 1, counts

    # 4. S2_WholeStory_Proved
    monkeypatch.setattr(
        "ebt_jepa.dual_process.extract_story_predictions",
        lambda *_a, **_kw: {"parse_conf": 0.99},
    )
    monkeypatch.setattr(
        "ebt_jepa.dual_process.compile_cached_story_predictions",
        lambda *_a, **_kw: (["Tall(alice)", "Tall(alice)"], {}),
    )
    counts = {"rel": 0, "horn": 0}
    m_rel = _MockRelEnc(high_conf=False)
    m_horn = _MockHornEnc("low")
    m_rel.register_forward_hook(_hook(counts, "rel"))
    m_horn.register_forward_hook(_hook(counts, "horn"))
    core = DualProcessVSACore(
        system1=s1,
        s1_tokenizer=tok,
        brick1_rel=m_rel,
        brick1_horn=m_horn,
        whole_story=nn.Identity(),  # type: ignore[arg-type]
        ws_tokenizer=tok,
        thresholds=thr,
        device="cpu",
    )
    r_ws = core.solve(["Alice tall."], "Alice tall.", mode="dual")
    assert r_ws.route == "S2_WholeStory_Proved" and r_ws.answer == "True", r_ws
    assert counts["rel"] == 1 and counts["horn"] == 1, counts

    # 5. S2_Abstain_Unknown, S1_LatentEnergy_Fallback, and S1_LatentEnergy
    monkeypatch.setattr(
        "ebt_jepa.dual_process.extract_story_predictions",
        lambda *_a, **_kw: {"parse_conf": 0.10},
    )
    counts = {"rel": 0, "horn": 0}
    m_rel = _MockRelEnc(high_conf=False)
    m_horn = _MockHornEnc("low")
    m_rel.register_forward_hook(_hook(counts, "rel"))
    m_horn.register_forward_hook(_hook(counts, "horn"))
    core = DualProcessVSACore(
        system1=s1,
        s1_tokenizer=tok,
        brick1_rel=m_rel,
        brick1_horn=m_horn,
        whole_story=nn.Identity(),  # type: ignore[arg-type]
        ws_tokenizer=tok,
        thresholds=thr,
        device="cpu",
    )
    r_abs = core.solve(["Alice tall."], "Alice tall.", mode="system2_only")
    assert r_abs.route == "S2_Abstain_Unknown" and r_abs.answer == "Unknown", r_abs
    assert counts["rel"] == 1 and counts["horn"] == 1, counts

    counts.update(rel=0, horn=0)
    r_fb = core.solve(["Alice tall."], "Alice tall.", mode="dual")
    r_s1 = core.solve(["Alice tall."], "Alice tall.", mode="system1_only")
    assert r_fb.route == "S1_LatentEnergy_Fallback" and r_fb.answer == r_s1.answer, (r_fb, r_s1)
    assert r_s1.route == "S1_LatentEnergy", r_s1
    assert counts["rel"] == 1 and counts["horn"] == 1, counts


def test_csp_seeded_determinism_equivariance_and_weights_cap() -> None:
    """Regression: seeded determinism for physics & planner, node permutation equivariance, and weights/cap/D_rack."""
    from ebt_jepa import (
        NeuralEnergyCSPPlanner,
        WeightedCSPInstance,
        evaluate_discrete_assignment,
        generate_weighted_csp,
        solve_csp_physics_ired,
    )

    inst = generate_weighted_csp(10, n_slots=4, avg_hard_deg=4.0, avg_aff_deg=4.0, forb_prob=0.10, cap_slack=1.15, seed=42)
    s1 = solve_csp_physics_ired(inst, n_replicas=24, n_steps=24, polish_passes=0, device="cpu", seed=42)
    s2 = solve_csp_physics_ired(inst, n_replicas=24, n_steps=24, polish_passes=0, device="cpu", seed=42)
    assert s1.assignment == s2.assignment and s1.hard_violations == s2.hard_violations and s1.soft_cost == s2.soft_cost

    torch.manual_seed(7)
    planner = NeuralEnergyCSPPlanner(d_hid=48, n_init_layers=3)
    p1 = planner.solve(inst, n_replicas=24, n_steps=24, polish_passes=0, seed=42)
    p2 = planner.solve(inst, n_replicas=24, n_steps=24, polish_passes=0, seed=42)
    assert p1.assignment == p2.assignment and p1.hard_violations == p2.hard_violations and p1.soft_cost == p2.soft_cost

    # Exact node permutation equivariance of predict_basin_logits
    perm = torch.tensor([3, 0, 7, 1, 9, 2, 8, 4, 6, 5], dtype=torch.long)
    Ah = inst.A_hard.unsqueeze(0)
    Ac = inst.A_aff.unsqueeze(0)
    Mf = inst.M_forb.unsqueeze(0)
    U = inst.U.unsqueeze(0)
    wt = inst.weights.unsqueeze(0) if inst.weights is not None else torch.ones((1, inst.n_nodes))
    logits_ref = planner.predict_basin_logits(Ah, Ac, Mf, U, weights=wt, noise_std=0.0)
    logits_perm = planner.predict_basin_logits(
        Ah[:, perm][:, :, perm],
        Ac[:, perm][:, :, perm],
        Mf[:, perm, :],
        U[:, perm, :],
        weights=wt[:, perm],
        noise_std=0.0,
    )
    assert torch.allclose(logits_perm, logits_ref[:, perm, :], atol=1e-5)

    # Explicit weights, cap, and D_rack verification
    A_hard = torch.zeros((4, 4))
    A_aff = torch.zeros((4, 4))
    A_aff[0, 1] = A_aff[1, 0] = 1.0
    M_forb = torch.zeros((4, 3))
    U_zero = torch.zeros((4, 3))
    weights = torch.tensor([2.0, 2.0, 1.0, 1.0])
    cap = torch.tensor([2.5, 2.5, 2.5])
    D_rack = torch.tensor([[0.0, 1.0, 3.0], [1.0, 0.0, 1.0], [3.0, 1.0, 0.0]])
    cap_inst = WeightedCSPInstance(A_hard, A_aff, M_forb, U_zero, weights=weights, cap=cap, D_rack=D_rack)

    hv_over, _ = evaluate_discrete_assignment(cap_inst, [0, 0, 1, 2])
    hv_ok, sc_near = evaluate_discrete_assignment(cap_inst, [0, 1, 2, 2])
    hv_far, sc_far = evaluate_discrete_assignment(cap_inst, [0, 2, 1, 1])
    assert hv_over > 1.0 and hv_ok == 0.0 and hv_far == 0.0
    assert sc_far > sc_near and abs(sc_near - 1.0) < 1e-5 and abs(sc_far - 3.0) < 1e-5

    sol_cap = solve_csp_physics_ired(cap_inst, n_replicas=32, n_steps=45, polish_passes=1, device="cpu", seed=42)
    hv_chk, _ = evaluate_discrete_assignment(cap_inst, sol_cap.assignment)
    assert sol_cap.feasible and hv_chk == 0.0, (sol_cap, hv_chk)


def test_unified_core_text_path_and_empty_slots() -> None:
    """Regression: K=0 empty slots return cleanly without IndexError; use_text_encoder=True works end-to-end."""
    from ebt_jepa import NeuralEnergyCSPPlanner, UnifiedCognitiveCore, generate_weighted_csp
    from ebt_jepa.slot_encoder import N_SLOTS, SUBJ_SPAN

    class _MockHornSpanEncoder(ByteSpanVSAEncoder):
        def __init__(self):
            super().__init__(d_model=64, n_heads=4, n_enc_layers=1, n_dec_layers=1, d_ff=128)

        def forward(self, byte_ids: torch.Tensor, word_mask: torch.Tensor) -> dict[str, torch.Tensor]:
            B, L, _ = byte_ids.shape
            sa = torch.full((B, N_SLOTS), -10.0)
            sa[:, 0] = 10.0
            sm = torch.full((B, N_SLOTS, 3), -10.0)
            sm[:, :, SUBJ_SPAN] = 10.0
            subj_l = torch.full((B, N_SLOTS, L), -10.0)
            pred_l = torch.full((B, N_SLOTS, L), -10.0)
            # Sentences look like "Task-00 is alpha-banned." -> word 0 = subj, words 1..2 = pred
            subj_l[:, 0, 0] = 10.0
            if L >= 3:
                pred_l[:, 0, 1:3] = 10.0
            elif L >= 2:
                pred_l[:, 0, 1] = 10.0
            return {
                "sent_rule_logits": torch.full((B,), -10.0),
                "slot_active_logits": sa,
                "slot_subj_mode_logits": sm,
                "slot_pol_logits": torch.full((B, N_SLOTS), -10.0),
                "subj_logits": subj_l,
                "pred_logits": pred_l,
            }

    core = UnifiedCognitiveCore(_MockHornSpanEncoder(), NeuralEnergyCSPPlanner(d_hid=48, n_init_layers=2), device="cpu")
    core.memory.upsert_fact_str("Task-00", "is alpha-banned", 0)

    # K=0 must return empty (N, 0) mask without IndexError on both vector and text paths
    for use_txt in (False, True):
        m_empty, cs_empty, _ = core.deduce_forbidden_matrix(["Task-00", "Task-01"], [], use_text_encoder=use_txt)
        assert m_empty.shape == (2, 0) and cs_empty == [], (use_txt, m_empty.shape, cs_empty)

    # use_text_encoder=True path must deduce Task-00 slot 0 ban and plan around it
    nodes = [f"Task-{i:02d}" for i in range(4)]
    preds = ["is alpha-banned", "is beta-banned"]
    m_txt, cs_txt, _ = core.deduce_forbidden_matrix(nodes, preds, use_text_encoder=True)
    assert m_txt.shape == (4, 2) and m_txt[0, 0].item() == 1.0 and m_txt.sum().item() == 1.0, m_txt
    assert len(cs_txt) == 1 and cs_txt[0].node_name == "Task-00", cs_txt

    inst = generate_weighted_csp(4, n_slots=2, avg_hard_deg=1.0, avg_aff_deg=1.0, forb_prob=0.0, seed=42)
    torch.manual_seed(42)
    res = core.plan_schedule(inst, slot_ban_predicates=preds, node_names=nodes, n_replicas=16, n_steps=24, use_text_encoder=True)
    assert res.deduced_forbidden_mask[0, 0].item() == 1.0 and res.assignment[0] != 0, res


def test_cli_utf8_and_demos(tmp_path: Path) -> None:
    """Regression: CLI works on Windows without `-X utf8`, supports --fol-demo/--csp-demo, and refuses silent fallback."""
    # 1. --demo without `-X utf8` (verifies UTF-8 stdout reconfiguration + Cyrillic preservation)
    p_demo = subprocess.run(
        [sys.executable, str(ROOT / "solve.py"), "--demo", "--json", "--device", "cpu"],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
        timeout=60,
    )
    rows = json.loads(p_demo.stdout)
    assert [r["answer"] for r in rows] == ["True", "False", "Unknown"], rows
    assert len(rows[0]["proof"]) == 2 and len(rows[1]["proof"]) == 2, rows

    # 1b. Direct Cyrillic stdout proof output without `-X utf8`
    p_cyr = subprocess.run(
        [
            sys.executable,
            str(ROOT / "solve.py"),
            "--theory",
            "FACT: Ксенон | открыл код | +",
            "--question",
            "QUERY: Ксенон | открыл код | +",
            "--json",
            "--device",
            "cpu",
        ],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
        timeout=60,
    )
    cyr_out = json.loads(p_cyr.stdout)
    assert cyr_out["answer"] == "True", cyr_out

    # 2. --fol-demo --json
    p_fol = subprocess.run(
        [sys.executable, str(ROOT / "solve.py"), "--fol-demo", "--json", "--device", "cpu"],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
        timeout=60,
    )
    fol_out = json.loads(p_fol.stdout)
    assert [c["answer"] for c in fol_out["cases"]] == ["True", "Unknown", "True", "Unknown"], fol_out
    assert fol_out["cases"][2]["parsed_args"] == ["zorv_9x", "ксенон_77"], fol_out

    # 3. --csp-demo --seed 42 --json determinism
    p_csp1 = subprocess.run(
        [sys.executable, str(ROOT / "solve.py"), "--csp-demo", "--seed", "42", "--json", "--device", "cpu"],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
        timeout=60,
    )
    p_csp2 = subprocess.run(
        [sys.executable, str(ROOT / "solve.py"), "--csp-demo", "--seed", "42", "--json", "--device", "cpu"],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
        timeout=60,
    )
    c1, c2 = json.loads(p_csp1.stdout), json.loads(p_csp2.stdout)
    assert c1["feasible"] is True and c1["hard_violations"] == 0.0, c1
    assert c1["assignment"] == c2["assignment"] and c1["soft_cost"] == c2["soft_cost"], (c1, c2)

    # 4. --unified-demo refuses missing checkpoints unless --allow-random-weights is passed
    miss_b1 = tmp_path / "missing_b1.pt"
    miss_bb = tmp_path / "missing_bb.pt"
    p_fail = subprocess.run(
        [
            sys.executable,
            str(ROOT / "solve.py"),
            "--unified-demo",
            "--brick1-ckpt",
            str(miss_b1),
            "--brick-b-ckpt",
            str(miss_bb),
            "--device",
            "cpu",
        ],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=60,
    )
    assert p_fail.returncode != 0, p_fail.stdout
    assert "missing" in p_fail.stderr.lower() and "--allow-random-weights" in p_fail.stderr, p_fail.stderr

    # 5. With --allow-random-weights it succeeds cleanly
    p_ok = subprocess.run(
        [
            sys.executable,
            str(ROOT / "solve.py"),
            "--unified-demo",
            "--brick1-ckpt",
            str(miss_b1),
            "--brick-b-ckpt",
            str(miss_bb),
            "--allow-random-weights",
            "--seed",
            "42",
            "--device",
            "cpu",
        ],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
        timeout=60,
    )
    u_out = json.loads(p_ok.stdout)
    assert {"t1", "t2_after_live_edit", "t3_after_rollback"} <= set(u_out.keys()), u_out


def test_brick_b_v2_2d_weights_scale_invariance_and_equivariance() -> None:
    """Phase 18: Brick B v2 handles 2D weights, arbitrary K, node permutation equivariance, and scale invariance."""
    from ebt_jepa import (
        NeuralEnergyCSPPlannerV2,
        WeightedCSPInstance,
        evaluate_discrete_assignment,
    )

    torch.manual_seed(18)
    planner = NeuralEnergyCSPPlannerV2(d_hid=48, n_init_layers=3)
    planner.eval()

    N, K = 7, 5
    A_hard = torch.zeros((N, N))
    A_hard[0, 1] = A_hard[1, 0] = 1.0
    A_hard[2, 3] = A_hard[3, 2] = 1.0
    A_aff = torch.zeros((N, N))
    A_aff[0, 4] = A_aff[4, 0] = 1.5
    A_aff[1, 5] = A_aff[5, 1] = 2.0
    M_forb = torch.zeros((N, K))
    M_forb[0, 0] = 1.0
    U = torch.rand((N, K)) * 3.0
    w_2d = torch.rand((N, K)) * 2.0 + 0.5
    cap = torch.tensor([3.5, 3.5, 4.0, 4.0, 4.0])
    idx = torch.arange(K, dtype=torch.float32)
    D_rack = (idx.unsqueeze(0) - idx.unsqueeze(1)).abs() / float(K - 1)

    # 1. Exact 2D-weight discrete evaluation
    inst = WeightedCSPInstance(A_hard, A_aff, M_forb, U, weights=w_2d, cap=cap, D_rack=D_rack)
    assign = [1, 2, 0, 3, 4, 0, 1]
    hv, sc = evaluate_discrete_assignment(inst, assign)
    expected_loads = [sum(float(w_2d[u, c]) for u in range(N) if assign[u] == c) for c in range(K)]
    expected_cap_ex = sum(max(0.0, ld - float(cap[c]) - 1e-5) for c, ld in enumerate(expected_loads))
    assert abs(hv - expected_cap_ex) < 1e-4, (hv, expected_cap_ex)

    # 2. Node-permutation equivariance
    perm = torch.tensor([4, 2, 6, 0, 5, 1, 3], dtype=torch.long)
    ref = planner.predict_basin_logits(
        A_hard.unsqueeze(0), A_aff.unsqueeze(0), M_forb.unsqueeze(0), U.unsqueeze(0),
        weights=w_2d.unsqueeze(0), cap=cap.unsqueeze(0), D_rack=D_rack, noise_std=0.0,
    )
    permed = planner.predict_basin_logits(
        A_hard[perm][:, perm].unsqueeze(0), A_aff[perm][:, perm].unsqueeze(0),
        M_forb[perm].unsqueeze(0), U[perm].unsqueeze(0),
        weights=w_2d[perm].unsqueeze(0), cap=cap.unsqueeze(0), D_rack=D_rack, noise_std=0.0,
    )
    assert torch.allclose(permed, ref[:, perm, :], atol=1e-5)

    # 3. Positive scaling invariance of weights/cap (dimensionless ratio w/cap)
    scaled_w = planner.predict_basin_logits(
        A_hard.unsqueeze(0), A_aff.unsqueeze(0), M_forb.unsqueeze(0), U.unsqueeze(0),
        weights=(w_2d * 1000.0).unsqueeze(0), cap=(cap * 1000.0).unsqueeze(0), D_rack=D_rack, noise_std=0.0,
    )
    assert torch.allclose(scaled_w, ref, atol=1e-4)

    # 4. Positive scaling invariance of D_rack
    scaled_d = planner.predict_basin_logits(
        A_hard.unsqueeze(0), A_aff.unsqueeze(0), M_forb.unsqueeze(0), U.unsqueeze(0),
        weights=w_2d.unsqueeze(0), cap=cap.unsqueeze(0), D_rack=D_rack * 50.0, noise_std=0.0,
    )
    assert torch.allclose(scaled_d, ref, atol=1e-4)

    # 5. Finite seeded solve on 2D weights
    s1 = planner.solve(inst, n_replicas=24, n_steps=24, polish_1opt_rounds=8, polish_2swap_rounds=4, seed=11)
    s2 = planner.solve(inst, n_replicas=24, n_steps=24, polish_1opt_rounds=8, polish_2swap_rounds=4, seed=11)
    assert s1.assignment == s2.assignment and s1.hard_violations == s2.hard_violations
    assert torch.isfinite(torch.tensor([s1.hard_violations, s1.soft_cost])).all()


def test_brick_b_v2_vectorized_1opt_2swap_polish_exactness() -> None:
    """Phase 18: Vectorized 1-opt + all-pairs 2-swap matches exact discrete evaluator on 1D, 2D, and QAP."""
    from ebt_jepa import WeightedCSPInstance, evaluate_discrete_assignment, generate_weighted_csp
    from ebt_jepa.ebm_csp import _vectorized_polish_replicas

    torch.manual_seed(2026)

    # 1. Coupled 1D datacenter CSP (tight capacity + conflicts + linear rack distance)
    inst1 = generate_weighted_csp(12, n_slots=4, avg_hard_deg=4.5, avg_aff_deg=5.0, forb_prob=0.20, cap_slack=1.05, seed=77)
    Ah, Ac, Mf, Ut, wt, capt, Dt = inst1.effective_tensors("cpu")
    c_init = torch.randint(0, 4, (16, 12))
    c_best, hv_p, sc_p = _vectorized_polish_replicas(c_init, Ah, Ac, Mf, Ut, wt, capt, Dt, n_1opt_rounds=12, n_2swap_rounds=6, top_r_2swap=8)
    hv_chk, sc_chk = evaluate_discrete_assignment(inst1, c_best)
    assert abs(hv_p - hv_chk) < 1e-4 and abs(sc_p - sc_chk) < 1e-4, ((hv_p, hv_chk), (sc_p, sc_chk))

    # 2. 2D slot-dependent weights (GAP-like, negative unary minimization)
    N, K = 10, 4
    U2 = -torch.randint(10, 30, (N, K)).float()
    w2 = torch.randint(5, 20, (N, K)).float()
    cap2 = torch.full((K,), 40.0)
    inst2 = WeightedCSPInstance(torch.zeros((N, N)), torch.zeros((N, N)), torch.zeros((N, K)), U2, weights=w2, cap=cap2)
    Ah2, Ac2, Mf2, Ut2, wt2, capt2, Dt2 = inst2.effective_tensors("cpu")
    c_init2 = torch.randint(0, K, (16, N))
    c_b2, hv2, sc2 = _vectorized_polish_replicas(c_init2, Ah2, Ac2, Mf2, Ut2, wt2, capt2, Dt2, n_1opt_rounds=12, n_2swap_rounds=6, top_r_2swap=8)
    hv2_c, sc2_c = evaluate_discrete_assignment(inst2, c_b2)
    assert abs(hv2 - hv2_c) < 1e-4 and abs(sc2 - sc2_c) < 1e-4, ((hv2, hv2_c), (sc2, sc2_c))

    # 3. Large-scale QAP objective (1e6 magnitude) verifying scale-free lexicographic acceptance
    Nq = 6
    Fq = torch.randint(0, 100, (Nq, Nq)).float()
    Fq = 0.5 * (Fq + Fq.T)
    Fq.fill_diagonal_(0.0)
    Dq = torch.randint(1, 500, (Nq, Nq)).float()
    Dq = 0.5 * (Dq + Dq.T)
    Dq.fill_diagonal_(0.0)
    inst_q = WeightedCSPInstance(torch.zeros((Nq, Nq)), Fq, torch.zeros((Nq, Nq)), torch.zeros((Nq, Nq)), weights=torch.ones(Nq), cap=torch.ones(Nq), D_rack=Dq)
    Ahq, Acq, Mfq, Utq, wtq, captq, Dtq = inst_q.effective_tensors("cpu")
    c_init_q = torch.randint(0, Nq, (16, Nq))
    c_bq, hvq, scq = _vectorized_polish_replicas(c_init_q, Ahq, Acq, Mfq, Utq, wtq, captq, Dtq, n_1opt_rounds=12, n_2swap_rounds=8, top_r_2swap=8)
    hvq_c, scq_c = evaluate_discrete_assignment(inst_q, c_bq)
    assert abs(hvq - hvq_c) < 1e-3 and abs(scq - scq_c) < 1e-2, ((hvq, hvq_c), (scq, scq_c))
    assert hvq_c == 0.0 and len(set(c_bq)) == Nq, (hvq_c, c_bq)


def test_brick_b_v2_cpsat_warmstart_hybrid() -> None:
    """Phase 18: Lazy-import OR-Tools CP-SAT warm-start handles 1D/2D weights, linear & Potts D_rack."""
    import pytest

    pytest.importorskip("ortools")
    from ebt_jepa import (
        WeightedCSPInstance,
        evaluate_discrete_assignment,
        generate_weighted_csp,
        solve_csp_cpsat_warmstart,
        solve_csp_physics_ired,
    )

    # 1. Linear D_rack + warm-start from Physics IRED
    inst_lin = generate_weighted_csp(12, n_slots=4, avg_hard_deg=4.5, avg_aff_deg=5.0, forb_prob=0.15, cap_slack=1.08, seed=18)
    warm = solve_csp_physics_ired(inst_lin, n_replicas=32, n_steps=30, polish_1opt_rounds=8, polish_2swap_rounds=4, normalize_scales=True, device="cpu", seed=18)
    sol_lin = solve_csp_cpsat_warmstart(inst_lin, warm_assignment=warm.assignment, time_limit_s=0.5, num_workers=2, seed=0)
    hv_l, sc_l = evaluate_discrete_assignment(inst_lin, sol_lin.assignment)
    assert sol_lin.feasible and hv_l == 0.0 and abs(sc_l - sol_lin.soft_cost) < 1e-4

    # 2. Potts D_rack (1 - I)
    inst_potts = generate_weighted_csp(10, n_slots=4, avg_hard_deg=4.0, avg_aff_deg=5.0, forb_prob=0.10, cap_slack=1.10, use_rack_distance=False, seed=19)
    sol_potts = solve_csp_cpsat_warmstart(inst_potts, time_limit_s=0.5, num_workers=2, seed=0)
    hv_p, sc_p = evaluate_discrete_assignment(inst_potts, sol_potts.assignment)
    assert sol_potts.feasible and hv_p == 0.0 and abs(sc_p - sol_potts.soft_cost) < 1e-4

    # 3. 2D weights (GAP-like)
    U = -torch.tensor([[10.0, 2.0, 5.0], [3.0, 12.0, 4.0], [6.0, 7.0, 15.0], [8.0, 9.0, 1.0]])
    w_2d = torch.tensor([[2.0, 5.0, 3.0], [4.0, 2.0, 5.0], [3.0, 4.0, 2.0], [2.0, 2.0, 6.0]])
    cap = torch.tensor([5.0, 5.0, 5.0])
    inst_2d = WeightedCSPInstance(torch.zeros((4, 4)), torch.zeros((4, 4)), torch.zeros((4, 3)), U, weights=w_2d, cap=cap)
    sol_2d = solve_csp_cpsat_warmstart(inst_2d, time_limit_s=0.5, num_workers=2, seed=0, scale=10)
    hv_2, sc_2 = evaluate_discrete_assignment(inst_2d, sol_2d.assignment)
    assert sol_2d.feasible and hv_2 == 0.0 and abs(sc_2 - (-46.0)) < 1e-4, (sol_2d, hv_2, sc_2)
