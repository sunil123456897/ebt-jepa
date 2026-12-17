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

from ebt_jepa import EBTJEPAReasoner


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
