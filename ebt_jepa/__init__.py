"""`ebt_jepa`: Continuous Hopfield-IRED + FHRR/Cleanup Energy-Based Reasoning Core."""

from .fhrr import FHRRAtomProjector, IntraWordByteJL, hopfield_cleanup
from .grounding import Atom, TRUE_ATOM, format_atom, ground_episode, parse_canonical_lines, verify_symbolic_tfu
from .hopfield_dag import (
    HopfieldHornDAGPlanner,
    HornProblem,
    collate_horn_problems,
    expand_continuous_lemmas,
    solve_single_goal_auto_depth,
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
    "solve_single_goal_auto_depth",
    "format_atom",
    "ground_episode",
    "parse_canonical_lines",
    "verify_symbolic_tfu",
    "EBTJEPAReasoner",
]
