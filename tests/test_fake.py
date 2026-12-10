import math

import pytest

from abm_replay.llm import Scorer, ScoreRequest
from abm_replay.llm.fake import FakeScorer

RAW = {"p": {"Kiko": math.log(0.6), "Momo": math.log(0.3)}}
TERMINATED = {"p": {"Kiko": math.log(0.5), "Momo": math.log(0.2)}}


def test_fake_satisfies_the_scorer_protocol() -> None:
    scorer: Scorer = FakeScorer(RAW)
    assert scorer.score(ScoreRequest("p", ("Kiko",))).raw.candidates == ("Kiko",)


def test_raw_only_request() -> None:
    result = FakeScorer(RAW).score(ScoreRequest("p", ("Kiko", "Momo")))
    assert result.terminated is None
    assert result.raw.lost_mass == pytest.approx(0.1)
    assert result.prefix_free
    assert result.metadata == {"scorer": "fake"}


def test_terminated_request() -> None:
    result = FakeScorer(RAW, TERMINATED).score(ScoreRequest("p", ("Kiko", "Momo"), "\n"))
    assert result.terminated is not None
    assert result.terminated.lost_mass == pytest.approx(0.3)
    assert result.terminated.probabilities == pytest.approx((5 / 7, 2 / 7))


def test_terminated_request_without_table_fails() -> None:
    with pytest.raises(ValueError, match="no terminated table"):
        FakeScorer(RAW).score(ScoreRequest("p", ("Kiko",), "\n"))


def test_unknown_prompt_fails_loudly() -> None:
    with pytest.raises(KeyError):
        FakeScorer(RAW).score(ScoreRequest("other", ("Kiko",)))


def test_calls_are_counted() -> None:
    scorer = FakeScorer(RAW)
    scorer.score_many([ScoreRequest("p", ("Kiko",)), ScoreRequest("p", ("Momo",))])
    assert scorer.calls == 2
