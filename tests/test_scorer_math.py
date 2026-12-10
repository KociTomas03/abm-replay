import math

import pytest

from abm_replay.llm import ScoreRequest, is_prefix_free, make_distribution
from abm_replay.llm.scorer import logsumexp


def test_half_and_quarter_leave_a_quarter_lost() -> None:
    d = make_distribution(["a", "b"], [math.log(0.5), math.log(0.25)])
    assert d.lost_mass == pytest.approx(0.25)
    assert d.probabilities == pytest.approx((2 / 3, 1 / 3))


def test_full_mass_means_no_loss() -> None:
    d = make_distribution(["a", "b", "c"], [math.log(0.2), math.log(0.3), math.log(0.5)])
    assert d.lost_mass == pytest.approx(0.0, abs=1e-12)
    assert d.probabilities == pytest.approx((0.2, 0.3, 0.5))


def test_overlapping_candidates_show_negative_loss() -> None:
    d = make_distribution(["Mo", "Momo"], [math.log(0.7), math.log(0.6)])
    assert d.lost_mass == pytest.approx(-0.3)


def test_tiny_probabilities_stay_accurate() -> None:
    d = make_distribution(["a", "b"], [-15.0, -12.0])
    assert d.lost_mass == pytest.approx(1 - math.exp(-15) - math.exp(-12), rel=1e-12)
    assert sum(d.probabilities) == pytest.approx(1.0)
    assert d.probabilities[1] / d.probabilities[0] == pytest.approx(math.exp(3))


def test_zero_probability_candidate_is_allowed() -> None:
    d = make_distribution(["a", "b"], [math.log(0.5), -math.inf])
    assert d.probabilities == (1.0, 0.0)


@pytest.mark.parametrize(
    "logprobs",
    [[-math.inf, -math.inf], [0.1, -1.0], [math.nan, -1.0]],
    ids=["all-zero", "positive", "nan"],
)
def test_invalid_logprobs_are_rejected(logprobs: list[float]) -> None:
    with pytest.raises(ValueError):
        make_distribution(["a", "b"], logprobs)


def test_length_mismatch_is_rejected() -> None:
    with pytest.raises(ValueError, match="one log-probability per candidate"):
        make_distribution(["a", "b"], [-1.0])


def test_logsumexp_matches_direct_sum() -> None:
    values = [-1.0, -2.0, -3.0]
    assert logsumexp(values) == pytest.approx(math.log(sum(math.exp(v) for v in values)))


@pytest.mark.parametrize(
    ("sequences", "expected"),
    [
        ([[1, 2], [1, 3], [4]], True),
        ([[1], [1, 2]], False),
        ([[1, 2], [1]], False),
        ([[5], [5]], False),
        (["Kiko", "Momo"], True),
        (["Mo", "Momo"], False),
        ([[7]], True),
    ],
)
def test_prefix_free(sequences: list, expected: bool) -> None:
    assert is_prefix_free(sequences) is expected


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"candidates": ()}, "at least one"),
        ({"candidates": ("a", "a")}, "unique"),
        ({"candidates": ("a",), "terminator": ""}, "terminator"),
    ],
)
def test_invalid_requests_are_rejected(kwargs: dict, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        ScoreRequest(prompt="p", **kwargs)
