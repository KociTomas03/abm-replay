import itertools
import math
from collections.abc import Sequence
from typing import Protocol

from abm_replay.llm.types import Distribution, ScoreRequest, ScoreResult


class Scorer(Protocol):
    def score(self, request: ScoreRequest) -> ScoreResult: ...

    def score_many(self, requests: Sequence[ScoreRequest]) -> list[ScoreResult]: ...


def logsumexp(values: Sequence[float]) -> float:
    peak = max(values)
    if peak == -math.inf:
        return -math.inf
    return peak + math.log(sum(math.exp(v - peak) for v in values))


def make_distribution(candidates: Sequence[str], logprobs: Sequence[float]) -> Distribution:
    """Build a distribution: lost mass and probabilities renormalised over the candidates."""
    if len(candidates) != len(logprobs):
        raise ValueError("one log-probability per candidate is required")
    if any(math.isnan(v) or v > 0 for v in logprobs):
        raise ValueError(f"log-probabilities must be <= 0: {logprobs}")
    total = logsumexp(logprobs)
    if total == -math.inf:
        raise ValueError("every candidate has probability zero")
    return Distribution(
        candidates=tuple(candidates),
        logprobs=tuple(logprobs),
        lost_mass=-math.expm1(total),
        probabilities=tuple(math.exp(v - total) for v in logprobs),
    )


def is_prefix_free(sequences: Sequence[Sequence[object]]) -> bool:
    """True if no sequence is a prefix of another (equal sequences count as prefixes)."""
    ordered = sorted(tuple(s) for s in sequences)
    return all(b[: len(a)] != a for a, b in itertools.pairwise(ordered))
