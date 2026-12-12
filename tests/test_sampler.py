import math

import pytest

from abm_replay.sampler import apply_temperature, draw, run_streams, sample

LOGPROBS = [math.log(0.6), math.log(0.3), math.log(0.1)]


def uniforms(streams, n: int = 5) -> list[list[float]]:
    return [[g.random() for _ in range(n)] for g in (streams.scheduler, *streams.agents)]


def test_same_master_seed_draws_identical_numbers() -> None:
    assert uniforms(run_streams(7, 3, 4)) == uniforms(run_streams(7, 3, 4))


@pytest.mark.parametrize(("seed", "run"), [(8, 3), (7, 4)])
def test_other_seed_or_run_draws_other_numbers(seed: int, run: int) -> None:
    assert uniforms(run_streams(seed, run, 4)) != uniforms(run_streams(7, 3, 4))


def test_streams_within_a_run_are_distinct() -> None:
    columns = uniforms(run_streams(0, 0, 6))
    assert len({tuple(c) for c in columns}) == 7


@pytest.mark.parametrize(
    ("temperature", "expected"),
    [
        (1.0, (0.6, 0.3, 0.1)),
        (0.5, (0.36 / 0.46, 0.09 / 0.46, 0.01 / 0.46)),
        (0.0, (1.0, 0.0, 0.0)),
    ],
)
def test_temperature_matches_hand_calculation(temperature, expected) -> None:
    assert apply_temperature(LOGPROBS, temperature) == pytest.approx(expected)


def test_temperature_zero_breaks_ties_by_order() -> None:
    assert apply_temperature([-1.0, -0.5, -0.5], 0) == (0.0, 1.0, 0.0)


def test_negative_temperature_is_rejected() -> None:
    with pytest.raises(ValueError):
        apply_temperature(LOGPROBS, -1)


def test_frequencies_match_the_distribution() -> None:
    rng = run_streams(2026, 0, 1).agents[0]
    n = 10_000
    probabilities = (0.6, 0.3, 0.1)
    counts = [0, 0, 0]
    for _ in range(n):
        counts[sample(probabilities, rng)] += 1
    chi_square = sum((c - n * p) ** 2 / (n * p) for c, p in zip(counts, probabilities, strict=True))
    assert chi_square < 13.82  # 0.999 quantile, 2 degrees of freedom


def test_zero_probability_is_never_sampled() -> None:
    rng = run_streams(1, 0, 1).agents[0]
    assert {sample((0.0, 1.0, 0.0), rng) for _ in range(1000)} == {1}


def test_draw_covers_the_range() -> None:
    rng = run_streams(1, 0, 1).scheduler
    assert {draw(rng, 5) for _ in range(1000)} == {0, 1, 2, 3, 4}
