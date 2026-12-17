"""
Standalone CLI for `ebt_jepa` (`solve.py`):
  Runs Soft VSA / Bochner-FHRR + Episodic Cleanup Horn-DAG reasoning (default `cosine_fc`
  backend, `<2 ms/task`, full DAG proof trace; optional `hopfield_gd` ablation backend)
  with honest `Unknown` (`UNPROVABLE`) refusal and implicative `P => Q` query support.

Examples:
  # Instant zero-weight demo (3 real cases: True, False, Unknown — runs in ~1s on CPU/GPU!)
  python -X utf8 -u solve.py --demo

  # Solve custom free-form English theory with local Qwen2.5-1.5B System-1 + Qwen3-Emb + Hopfield System-2
  python -X utf8 -u solve.py --use-qwen ^
    --theory "The circuit has the switch. The switch is on. If the circuit has the switch and the switch is on then the circuit is complete." ^
    --question "The circuit is not complete."
"""

from __future__ import annotations

import argparse
import json

from pathlib import Path

from ebt_jepa import (
    ByteSpanVSAEncoder,
    EBTJEPAReasoner,
    NeuralEnergyCSPPlanner,
    UnifiedCognitiveCore,
    generate_weighted_csp,
)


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


def main() -> None:
    ap = argparse.ArgumentParser(description="EBT-JEPA Soft VSA / Bochner-FHRR Neuro-Symbolic Reasoner CLI")
    ap.add_argument("--demo", action="store_true", help="Run 3 built-in zero-weight demo cases (True, False, Unknown)")
    ap.add_argument("--unified-demo", action="store_true", help="Run Phase 14 Unified 0%-LLM Core demo (Bricks 1 + V + B)")
    ap.add_argument("--theory", type=str, default="", help="Theory text (canonical FACT/RULE lines, or free English with --use-qwen)")
    ap.add_argument("--question", type=str, default="", help="Query text (canonical QUERY/RULE line, or free English with --use-qwen)")
    ap.add_argument("--forbidden", type=str, default="", help="Optional canonical FACT lines marking forbidden intermediate states")
    ap.add_argument("--backend", type=str, choices=("cosine_fc", "hopfield_gd"), default="cosine_fc", help="System-2 backend ('cosine_fc' default <2ms, or 'hopfield_gd' legacy GD)")
    ap.add_argument("--use-qwen", action="store_true", help="Use Qwen2.5-1.5B-Instruct local parser + Qwen3-Embedding-0.6B")
    ap.add_argument("--parser-model", type=str, default="Qwen/Qwen2.5-1.5B-Instruct", help="HF causal LM for --use-qwen System-1 parsing")
    ap.add_argument("--tau", type=float, default=-9.55, help="Energy/score provability threshold (calibrated on ProofWriter val)")
    ap.add_argument("--device", type=str, default=None, help="Device override ('cuda' or 'cpu')")
    ap.add_argument("--json", action="store_true", help="Print machine-readable JSON output")
    args = ap.parse_args()

    if args.unified_demo:
        import torch

        dev = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
        root = Path(__file__).resolve().parent
        b1_p = root / "results" / "phase11_zeroshot_std.pt"
        bb_p = root / "results" / "phase13_brick_b_neural_ired_csp.pt"
        use_text = b1_p.exists() and bb_p.exists()
        if use_text:
            core = UnifiedCognitiveCore.from_checkpoints(b1_p, bb_p, device=dev)
        else:
            core = UnifiedCognitiveCore(ByteSpanVSAEncoder(), NeuralEnergyCSPPlanner(), device=dev)

        slot_preds = ["is alpha-banned", "is beta-banned", "is gamma-banned", "is delta-banned"]
        nodes = [f"Task-{i:02d}" for i in range(8)]
        inst = generate_weighted_csp(8, avg_hard_deg=4.0, avg_aff_deg=4.0, forb_prob=0.0, cap_slack=1.10, seed=42)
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

        out_obj = {
            "mode": "0%-LLM checkpoints (Bricks 1+V+B)" if use_text else "0-weight fallback (Bricks V+B)",
            "total_params": core.total_params,
            "t1": {"feasible": r1.feasible, "soft_cost": round(r1.soft_cost, 2), "bans": [(c.node_name, c.slot_name) for c in r1.deduced_constraints], "ms": round(r1.total_ms, 1)},
            "t2_after_live_edit": {"feasible": r2.feasible, "soft_cost": round(r2.soft_cost, 2), "bans": [(c.node_name, c.slot_name) for c in r2.deduced_constraints], "ms": round(r2.total_ms, 1)},
            "t3_after_rollback": {"feasible": r3.feasible, "soft_cost": round(r3.soft_cost, 2), "bans": [(c.node_name, c.slot_name) for c in r3.deduced_constraints], "ms": round(r3.total_ms, 1)},
        }
        print(json.dumps(out_obj, indent=2, ensure_ascii=False))
        return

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
