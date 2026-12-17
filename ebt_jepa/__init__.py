"""`ebt_jepa`: Soft VSA / Bochner-FHRR Neuro-Symbolic Reasoning Core (+ legacy Hopfield-IRED GD backend)."""

from .fhrr import FHRRAtomProjector, IntraWordByteJL, hopfield_cleanup
from .grounding import (
    Atom,
    TRUE_ATOM,
    format_atom,
    ground_episode,
    parse_canonical_lines,
    parse_canonical_logic,
    parse_query_spec,
    parse_query_spec_v2,
    verify_symbolic_tfu,
)
from .hopfield_dag import (
    HopfieldHornDAGPlanner,
    HornProblem,
    collate_horn_problems,
    expand_continuous_lemmas,
    solve_disjunctive_cosine_fc,
    solve_single_goal_auto_depth,
    solve_single_goal_cosine_fc,
)
from .pipeline import EBTJEPAReasoner

__all__ = [
    "Atom",
    "TRUE_ATOM",
    "IntraWordByteJL",
    "FHRRAtomProjector",
    "hopfield_cleanup",
    "HopfieldHornDAGPlanner",
    "HornProblem",
    "collate_horn_problems",
    "expand_continuous_lemmas",
    "solve_single_goal_cosine_fc",
    "solve_disjunctive_cosine_fc",
    "solve_single_goal_auto_depth",
    "format_atom",
    "ground_episode",
    "parse_canonical_lines",
    "parse_canonical_logic",
    "parse_query_spec",
    "parse_query_spec_v2",
    "verify_symbolic_tfu",
    "EBTJEPAReasoner",
]
