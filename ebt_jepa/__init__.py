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
from .relational_fol import (
    REL_TRUE,
    RelAtom,
    compile_fol_clauses,
    make_byte_jl_vec_fn,
    parse_fol_ast,
    score_relational_fol_vsa,
)
from .slot_encoder import (
    ByteSpanVSAEncoder,
    VectorSlotAtom,
    encode_word_bytes_batch,
    extract_vector_slots_from_batch,
    solve_vector_episode_zero_llm,
    tokenize_words,
)
from .vsa_memory import (
    EditableVSAMemory,
    MemoryQueryResult,
    MemoryRevision,
    MemoryRule,
)

__all__ = [
    "Atom",
    "TRUE_ATOM",
    "RelAtom",
    "REL_TRUE",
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
    "compile_fol_clauses",
    "parse_fol_ast",
    "score_relational_fol_vsa",
    "make_byte_jl_vec_fn",
    "ByteSpanVSAEncoder",
    "VectorSlotAtom",
    "tokenize_words",
    "encode_word_bytes_batch",
    "extract_vector_slots_from_batch",
    "solve_vector_episode_zero_llm",
    "EditableVSAMemory",
    "MemoryQueryResult",
    "MemoryRevision",
    "MemoryRule",
    "EBTJEPAReasoner",
]
