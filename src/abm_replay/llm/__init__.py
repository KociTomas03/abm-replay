"""Turning a prompt and a fixed set of candidate actions into a probability distribution."""

from abm_replay.llm.scorer import Scorer, is_prefix_free, make_distribution
from abm_replay.llm.types import Distribution, ScoreRequest, ScoreResult

__all__ = [
    "Distribution",
    "ScoreRequest",
    "ScoreResult",
    "Scorer",
    "is_prefix_free",
    "make_distribution",
]
