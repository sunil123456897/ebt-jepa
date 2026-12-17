"""Core verification suite for `ebt_jepa` (`tests/test_ebt_jepa_core.py`)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

from ebt_jepa import (
    EBTJEPAReasoner,
    FHRRAtomProjector,
    HopfieldHornDAGPlanner,
    HornProblem,
    IntraWordByteJL,
    collate_horn_problems,
    ground_episode,
    hopfield_cleanup,
    parse_canonical_lines,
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
    """End-to-end EBTJEPAReasoner must solve multi-step True, False (NOT Q), and Unknown/Forbidden cleanly."""
    torch.manual_seed(123)
    reasoner = EBTJEPAReasoner(embedder="byte_jl", tau=-9.70, max_depth=2, n_commit_waves=3, n_gd=45, n_restarts=16, device="cpu")

    rules_txt = """
    FACT: Erin | is cold | +
    FACT: Erin | is round | +
    RULE: X | is round | + ; X | is cold | + => X | is blue | +
    RULE: X | is blue | + => X | is furry | +
    """
    # 1. Multi-step True (S*=2)
    r_true = reasoner.solve_canonical(rules_txt, "QUERY: Erin | is furry | +")
    assert r_true["answer"] == "True", r_true
    assert r_true["selected_depth"] == 2

    # 2. Negated query -> False (proves Erin is furry!)
    r_false = reasoner.solve_canonical(rules_txt, "QUERY: Erin | is furry | -")
    assert r_false["answer"] == "False", r_false

    # 3. Unprovable query -> Unknown
    r_unk = reasoner.solve_canonical(rules_txt, "QUERY: Erin | is kind | +")
    assert r_unk["answer"] == "Unknown", r_unk

    # 4. Forbidden intermediate lemma blocks proof -> Unknown
    r_forb = reasoner.solve_canonical(rules_txt, "QUERY: Erin | is furry | +", "FACT: Erin | is blue | +")
    assert r_forb["answer"] == "Unknown", r_forb

    # 5. Cross-check against symbolic verifier
    rf, rr = parse_canonical_lines(rules_txt)
    qf, _ = parse_canonical_lines("QUERY: Erin | is furry | +")
    assert verify_symbolic_tfu(ground_episode(rf, rr, qf[0])) == "True"


def test_deep_5hop_branching_dag_via_iterative_commit() -> None:
    """Iterative continuous commit-cycle must solve a deep 5-hop branching DAG (6 binary firings) AND reject forbidden paths."""
    torch.manual_seed(321)
    reasoner = EBTJEPAReasoner(embedder="byte_jl", tau=-9.70, max_depth=2, n_commit_waves=4, n_gd=45, n_restarts=16, device="cpu")
    rules_txt = """
    FACT: Alpha | is p0 | +
    FACT: Alpha | is q0 | +
    RULE: X | is p0 | + ; X | is q0 | + => X | is p1 | +
    RULE: X | is p1 | + => X | is p2 | +
    RULE: X | is p2 | + ; X | is p0 | + => X | is p3 | +
    RULE: X | is p3 | + => X | is p4 | +
    RULE: X | is p4 | + ; X | is p2 | + => X | is goal | +
    """
    r_ok = reasoner.solve_canonical(rules_txt, "QUERY: Alpha | is goal | +")
    assert r_ok["answer"] == "True", r_ok
    r_blk = reasoner.solve_canonical(rules_txt, "QUERY: Alpha | is goal | +", "FACT: Alpha | is p3 | +")
    assert r_blk["answer"] == "Unknown", r_blk


def test_cli_demo_json_smoke() -> None:
    """CLI `solve.py --demo --json` must exit 0 and return True, False, Unknown on the 3 demo cases."""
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
