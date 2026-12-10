from collections.abc import Mapping, Sequence

from abm_replay.llm.scorer import is_prefix_free, make_distribution
from abm_replay.llm.types import ScoreRequest, ScoreResult

Table = Mapping[str, Mapping[str, float]]


class FakeScorer:
    """Scorer that looks log-probabilities up in fixed tables: prompt -> candidate -> value.

    Used by every test that should not need a model. `calls` counts scored requests.
    """

    def __init__(self, raw: Table, terminated: Table | None = None) -> None:
        self._raw = raw
        self._terminated = terminated
        self.calls = 0

    def score(self, request: ScoreRequest) -> ScoreResult:
        self.calls += 1
        raw = [self._raw[request.prompt][c] for c in request.candidates]
        terminated = None
        if request.terminator is not None:
            if self._terminated is None:
                raise ValueError("this FakeScorer has no terminated table")
            values = [self._terminated[request.prompt][c] for c in request.candidates]
            terminated = make_distribution(request.candidates, values)
        return ScoreResult(
            request=request,
            raw=make_distribution(request.candidates, raw),
            terminated=terminated,
            prefix_free=is_prefix_free(request.candidates),
            metadata={"scorer": "fake"},
        )

    def score_many(self, requests: Sequence[ScoreRequest]) -> list[ScoreResult]:
        return [self.score(r) for r in requests]
