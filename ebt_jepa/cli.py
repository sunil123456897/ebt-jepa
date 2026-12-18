"""
Package CLI for `ebt_jepa` (`ebt-jepa` console script and `solve.py` wrapper):
  Runs Soft VSA / Bochner-FHRR + Episodic Cleanup Horn-DAG reasoning (default `cosine_fc`
  backend, optional `hopfield_gd` ablation backend), relational FOL demos, seeded CSP demos,
  and the Phase 14 Unified Cognitive Core demo.

Examples:
  # Instant zero-weight demo (3 cases: True, False, Unknown)
  ebt-jepa --demo --device cpu
  python solve.py --demo --json --device cpu

  # Zero-weight relational FOL demo (quantifier soundness + Cyrillic entity preservation)
  ebt-jepa --fol-demo --json

  # Zero-weight seeded Weighted CSP demo (N=8, K=4)
  ebt-jepa --csp-demo --seed 42 --json

  # Phase 14 Unified 0%-LLM Core demo (Bricks 1 + V + B)
  ebt-jepa --unified-demo --device cpu
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

from .ebm_csp import (
    NeuralEnergyCSPPlanner,
    evaluate_discrete_assignment,
    generate_weighted_csp,
    solve_csp_physics_ired,
)
from .fhrr import FHRRAtomProjector, IntraWordByteJL
from .pipeline import EBTJEPAReasoner
from .relational_fol import FolLit, make_byte_jl_vec_fn, parse_fol_ast, score_relational_fol_vsa
from .slot_encoder import ByteSpanVSAEncoder
from .unified_core import UnifiedCognitiveCore


DEMO_CASES = [
    (
        "1. Multi-Step Horn DAG (True, S*=2)",
        """
        FACT: Erin | is cold | +
        FACT: Erin | is round | +
        FACT: Erin | is smart | +
        RULE: X | is round | + ; X | is cold | + => X | is blue | +
        RULE: X | is blue | + => X | is furry | +
        RULE: X | is kind | + => X | is cold | +
        """,
        "QUERY: Erin | is furry | +",
        "",
    ),
    (
        "2. Negated Query Refutation (False, S*=2 — proves NOT Q!)",
        """
        FACT: the circuit | has the switch | +
        FACT: the switch | is on | +
        FACT: the circuit | has the light bulb | +
        RULE: the circuit | has the switch | + ; the switch | is on | + => the circuit | is complete | +
        RULE: the circuit | is complete | + ; the circuit | has the light bulb | + => the light bulb | is glowing | +
        """,
        "QUERY: the light bulb | is glowing | -",
        "",
    ),
    (
        "3. Open-World Unprovable / Forbidden Trap (Unknown -> Honest Refusal!)",
        """
        FACT: Ксенон | открыл код-Z9Q4 | +
        FACT: Орион | получил сигнал | +
        RULE: Ксенон | открыл код-Z9Q4 | + ; Орион | получил сигнал | + => Титан | активирован | +
        RULE: Титан | активирован | + => Лира | открыла шлюз-R5K8 | +
        """,
        "QUERY: Лира | открыла шлюз-R5K8 | +",
        "FACT: Титан | активирован | +",
    ),
]


def _configure_utf8_streams() -> None:
    """Reconfigure stdout/stderr to UTF-8 on Windows so CLI works without `-X utf8`."""
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except (AttributeError, ValueError, OSError):
                pass


def _resolve_default_ckpt(filename: str) -> Path:
    cwd_path = Path.cwd() / "results" / filename
    if cwd_path.exists():
        return cwd_path
    repo_path = Path(__file__).resolve().parent.parent / "results" / filename
    return repo_path


def _verdict_from_energies(et: float, ef: float, tau: float = -9.50) -> str:
    if et <= tau and ef > tau:
        return "True"
    if ef <= tau and et > tau:
        return "False"
    return "Unknown"


def _run_fol_demo(device: str, seed: int | None) -> dict[str, Any]:
    import torch

    if seed is not None:
        torch.manual_seed(seed)
    jl = IntraWordByteJL(d_out=128, seed=2026)
    fhrr = FHRRAtomProjector(d_emb=128, d_freq=128, seed=7070)
    vec_fn = make_byte_jl_vec_fn(jl, device=device)

    # 1. Valid quantifier weakening: ∃y ∀x Loves(x, y) |- ∀x ∃y Loves(x, y)
    p_valid = ["∃y ∀x Loves(x, y)", "P(a)", "P(b)"]
    q_valid = "∀x ∃y Loves(x, y)"
    et1, ef1, m1 = score_relational_fol_vsa(p_valid, q_valid, fhrr, vec_fn)

    # 2. Invalid quantifier swap: ∀x ∃y Loves(x, y) |/- ∃y ∀x Loves(x, y) -> honest Unknown
    p_swap = ["∀x ∃y Loves(x, y)", "P(a)", "P(b)"]
    q_swap = "∃y ∀x Loves(x, y)"
    et2, ef2, m2 = score_relational_fol_vsa(p_swap, q_swap, fhrr, vec_fn)

    # 3. Cyrillic entity preservation + role-swap safety
    cyr_formula = "Mentors(zorv_9x, ксенон_77)"
    ast = parse_fol_ast(cyr_formula)
    cyr_args = list(ast.args) if isinstance(ast, FolLit) else []
    et3, ef3, m3 = score_relational_fol_vsa([cyr_formula], cyr_formula, fhrr, vec_fn)
    et4, ef4, m4 = score_relational_fol_vsa([cyr_formula], "Mentors(ксенон_77, zorv_9x)", fhrr, vec_fn)

    return {
        "demo": "fol",
        "device": device,
        "cases": [
            {
                "case": "Valid quantifier weakening (∃y ∀x -> ∀x ∃y)",
                "premises": p_valid,
                "query": q_valid,
                "answer": _verdict_from_energies(et1, ef1),
                "energy_true": round(float(et1), 4),
                "energy_false": round(float(ef1), 4),
                "parse_ok": bool(m1.get("parse_ok", False)),
            },
            {
                "case": "Invalid quantifier swap (∀x ∃y -> ∃y ∀x, soundness refusal)",
                "premises": p_swap,
                "query": q_swap,
                "answer": _verdict_from_energies(et2, ef2),
                "energy_true": round(float(et2), 4),
                "energy_false": round(float(ef2), 4),
                "parse_ok": bool(m2.get("parse_ok", False)),
            },
            {
                "case": "Cyrillic entity preservation (exact match)",
                "premises": [cyr_formula],
                "query": cyr_formula,
                "parsed_args": cyr_args,
                "answer": _verdict_from_energies(et3, ef3),
                "energy_true": round(float(et3), 4),
                "energy_false": round(float(ef3), 4),
                "parse_ok": bool(m3.get("parse_ok", False)),
            },
            {
                "case": "Cyrillic entity role-swap safety",
                "premises": [cyr_formula],
                "query": "Mentors(ксенон_77, zorv_9x)",
                "answer": _verdict_from_energies(et4, ef4),
                "energy_true": round(float(et4), 4),
                "energy_false": round(float(ef4), 4),
                "parse_ok": bool(m4.get("parse_ok", False)),
            },
        ],
    }


def _run_csp_demo(device: str, seed: int) -> dict[str, Any]:
    inst = generate_weighted_csp(
        8,
        n_slots=4,
        avg_hard_deg=4.0,
        avg_aff_deg=4.0,
        forb_prob=0.10,
        cap_slack=1.15,
        seed=seed,
    )
    sol = solve_csp_physics_ired(
        inst,
        n_replicas=32,
        n_steps=45,
        polish_passes=1,
        device=device,
        seed=seed,
    )
    hv_chk, sc_chk = evaluate_discrete_assignment(inst, sol.assignment)
    return {
        "demo": "csp",
        "device": device,
        "seed": seed,
        "n_nodes": inst.n_nodes,
        "n_slots": inst.n_slots,
        "feasible": bool(hv_chk <= 1e-4),
        "hard_violations": round(float(hv_chk), 6),
        "soft_cost": round(float(sc_chk), 4),
        "assignment": [int(x) for x in sol.assignment],
        "latency_ms": round(float(sol.latency_ms), 2),
        "method": sol.method,
    }


def _run_unified_demo(args: argparse.Namespace) -> dict[str, Any]:
    import torch

    dev = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    seed = 42 if args.seed is None else int(args.seed)
    torch.manual_seed(seed)

    b1_p = Path(args.brick1_ckpt) if args.brick1_ckpt else _resolve_default_ckpt("phase11_zeroshot_std.pt")
    bb_p = Path(args.brick_b_ckpt) if args.brick_b_ckpt else _resolve_default_ckpt("phase13_brick_b_neural_ired_csp.pt")

    missing = [str(p) for p in (b1_p, bb_p) if not p.exists()]
    if missing and not args.allow_random_weights:
        msg = (
            "Error: --unified-demo requires trained checkpoints, missing: "
            + ", ".join(missing)
            + ".\nPass custom paths via --brick1-ckpt / --brick-b-ckpt, "
            + "or explicitly opt into untrained fallback with --allow-random-weights."
        )
        print(msg, file=sys.stderr)
        raise SystemExit(2)

    use_text = not missing
    if use_text:
        core = UnifiedCognitiveCore.from_checkpoints(b1_p, bb_p, device=dev)
    else:
        core = UnifiedCognitiveCore(ByteSpanVSAEncoder(), NeuralEnergyCSPPlanner(), device=dev)

    slot_preds = ["is alpha-banned", "is beta-banned", "is gamma-banned", "is delta-banned"]
    nodes = [f"Task-{i:02d}" for i in range(8)]
    inst = generate_weighted_csp(
        8, avg_hard_deg=4.0, avg_aff_deg=4.0, forb_prob=0.0, cap_slack=1.10, seed=seed
    )
    inst.node_names = nodes

    if use_text:
        core.ingest_texts([
            "Task-00 is legacy.",
            "Task-02 is volatile.",
            "If something is legacy then it is fragile.",
            "If something is fragile then it is alpha-banned.",
            "If something is volatile then it is unstable.",
            "If something is unstable then it is beta-banned.",
        ])
    else:
        core.memory.upsert_fact_str("Task-00", "is legacy", 0)
        core.memory.upsert_fact_str("Task-02", "is volatile", 0)
        core.memory.insert_rule_str([("X", "is legacy", 0)], ("X", "is fragile", 0))
        core.memory.insert_rule_str([("X", "is fragile", 0)], ("X", "is alpha-banned", 0))
        core.memory.insert_rule_str([("X", "is volatile", 0)], ("X", "is unstable", 0))
        core.memory.insert_rule_str([("X", "is unstable", 0)], ("X", "is beta-banned", 0))

    snap = core.snapshot()
    r1 = core.plan_schedule(inst, slot_ban_predicates=slot_preds, node_names=nodes, use_text_encoder=use_text)
    if use_text:
        core.revise_texts(["Task-00 is not legacy.", "Task-03 is legacy."])
    else:
        core.memory.upsert_fact_str("Task-00", "is legacy", 1)
        core.memory.upsert_fact_str("Task-03", "is legacy", 0)
    r2 = core.plan_schedule(inst, slot_ban_predicates=slot_preds, node_names=nodes, use_text_encoder=use_text)
    core.rollback(snap)
    r3 = core.plan_schedule(inst, slot_ban_predicates=slot_preds, node_names=nodes, use_text_encoder=use_text)

    return {
        "mode": "0%-LLM checkpoints (Bricks 1+V+B)" if use_text else "random-weight fallback (Bricks V+B)",
        "seed": seed,
        "total_params": core.total_params,
        "t1": {
            "feasible": r1.feasible,
            "soft_cost": round(r1.soft_cost, 2),
            "bans": [(c.node_name, c.slot_name) for c in r1.deduced_constraints],
            "ms": round(r1.total_ms, 1),
        },
        "t2_after_live_edit": {
            "feasible": r2.feasible,
            "soft_cost": round(r2.soft_cost, 2),
            "bans": [(c.node_name, c.slot_name) for c in r2.deduced_constraints],
            "ms": round(r2.total_ms, 1),
        },
        "t3_after_rollback": {
            "feasible": r3.feasible,
            "soft_cost": round(r3.soft_cost, 2),
            "bans": [(c.node_name, c.slot_name) for c in r3.deduced_constraints],
            "ms": round(r3.total_ms, 1),
        },
    }


def main(argv: list[str] | None = None) -> None:
    _configure_utf8_streams()

    ap = argparse.ArgumentParser(
        description="EBT-JEPA Soft VSA / Bochner-FHRR Neuro-Symbolic Reasoner CLI"
    )
    ap.add_argument("--demo", action="store_true", help="Run 3 built-in zero-weight demo cases (True, False, Unknown)")
    ap.add_argument("--fol-demo", action="store_true", help="Run zero-weight relational FOL demo (soundness + Cyrillic)")
    ap.add_argument("--csp-demo", action="store_true", help="Run zero-weight seeded Weighted CSP demo (N=8, K=4)")
    ap.add_argument("--unified-demo", action="store_true", help="Run Phase 14 Unified 0%%-LLM Core demo (Bricks 1 + V + B)")
    ap.add_argument("--brick1-ckpt", type=str, default=None, help="Path to Brick 1 checkpoint for --unified-demo")
    ap.add_argument("--brick-b-ckpt", type=str, default=None, help="Path to Brick B checkpoint for --unified-demo")
    ap.add_argument(
        "--allow-random-weights",
        action="store_true",
        help="Allow --unified-demo to fall back to untrained random weights if checkpoints are missing",
    )
    ap.add_argument("--seed", type=int, default=None, help="Random seed for deterministic runs")
    ap.add_argument("--theory", type=str, default="", help="Theory text (canonical FACT/RULE lines, or free English with --use-qwen)")
    ap.add_argument("--question", type=str, default="", help="Query text (canonical QUERY/RULE line, or free English with --use-qwen)")
    ap.add_argument("--forbidden", type=str, default="", help="Optional canonical FACT lines marking forbidden intermediate states")
    ap.add_argument(
        "--backend",
        type=str,
        choices=("cosine_fc", "hopfield_gd"),
        default="cosine_fc",
        help="System-2 backend ('cosine_fc' default <2ms, or 'hopfield_gd' legacy GD)",
    )
    ap.add_argument("--use-qwen", action="store_true", help="Use Qwen2.5-1.5B-Instruct local parser + Qwen3-Embedding-0.6B")
    ap.add_argument("--parser-model", type=str, default="Qwen/Qwen2.5-1.5B-Instruct", help="HF causal LM for --use-qwen System-1 parsing")
    ap.add_argument("--tau", type=float, default=-9.55, help="Energy/score provability threshold (calibrated on ProofWriter val)")
    ap.add_argument("--device", type=str, default=None, help="Device override ('cuda' or 'cpu')")
    ap.add_argument("--json", action="store_true", help="Print machine-readable JSON output")
    args = ap.parse_args(argv)

    if args.fol_demo:
        dev = args.device or "cpu"
        out_obj = _run_fol_demo(dev, args.seed)
        if args.json:
            print(json.dumps(out_obj, indent=2, ensure_ascii=False))
        else:
            for c in out_obj["cases"]:
                print(f"\n=== {c['case']} ===")
                print(f"  Verdict: {c['answer']} | E(T)={c['energy_true']:.2f}, E(F)={c['energy_false']:.2f}")
                if "parsed_args" in c:
                    print(f"  Parsed args: {c['parsed_args']}")
        return

    if args.csp_demo:
        dev = args.device or "cpu"
        seed = 42 if args.seed is None else int(args.seed)
        out_obj = _run_csp_demo(dev, seed)
        if args.json:
            print(json.dumps(out_obj, indent=2, ensure_ascii=False))
        else:
            print(
                f"CSP N={out_obj['n_nodes']} K={out_obj['n_slots']} seed={out_obj['seed']} | "
                f"feasible={out_obj['feasible']} hard_viol={out_obj['hard_violations']} "
                f"soft_cost={out_obj['soft_cost']:.4f} | {out_obj['latency_ms']:.2f} ms"
            )
            print(f"  Assignment: {out_obj['assignment']}")
        return

    if args.unified_demo:
        out_obj = _run_unified_demo(args)
        print(json.dumps(out_obj, indent=2, ensure_ascii=False))
        return

    if args.seed is not None:
        import torch

        torch.manual_seed(int(args.seed))

    embedder = "qwen3" if args.use_qwen else "byte_jl"
    reasoner = EBTJEPAReasoner(embedder=embedder, backend=args.backend, tau=args.tau, device=args.device)

    if args.demo or (not args.theory and not args.question):
        outs = []
        for title, rules_txt, q_txt, forb_txt in DEMO_CASES:
            res = reasoner.solve_canonical(rules_txt, q_txt, forb_txt)
            outs.append({"case": title, **res})
            if not args.json:
                print(f"\n=== {title} ===")
                print(
                    f"  Verdict: {res['answer']} | E(Q)={res['energy_q']:.2f}, "
                    f"E(NOT Q)={res['energy_not_q']:.2f} (tau={res['tau']:.2f}) | S*={res['selected_depth']}"
                )
                if res["answer"] == "Unknown":
                    print("    Proof: none (honestly refused as UNPROVABLE)")
                else:
                    for i, step in enumerate(res["proof"], 1):
                        print(f"    Step {i}: {step}")
        if args.json:
            print(json.dumps(outs, indent=2, ensure_ascii=False))
        return

    if args.use_qwen:
        res = reasoner.solve_natural_language(args.theory, args.question, parser_model=args.parser_model)
    else:
        res = reasoner.solve_canonical(args.theory, args.question, args.forbidden)

    if args.json:
        print(json.dumps(res, indent=2, ensure_ascii=False))
    else:
        print(
            f"Verdict: {res['answer']} | E(Q)={res['energy_q']:.2f}, "
            f"E(NOT Q)={res['energy_not_q']:.2f} (tau={res['tau']:.2f}) | S*={res['selected_depth']}"
        )
        if res["answer"] == "Unknown":
            print("  Proof: none (honestly refused as UNPROVABLE)")
        else:
            for i, step in enumerate(res["proof"], 1):
                print(f"  Step {i}: {step}")


if __name__ == "__main__":
    main()
