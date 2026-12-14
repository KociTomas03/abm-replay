import io
import json

import pytest

from abm_replay.minimal import SpeakerHearer, evaluate, exponent, main, play
from abm_replay.sampler import run_streams


def inventories(game: SpeakerHearer) -> list[list[int]]:
    return [agent.words for agent in game.agents]


def test_hand_traced_game() -> None:
    game = SpeakerHearer(3)
    streams = run_streams(0, 0, 3)

    event = game.interact(0, 1, streams)[0]  # agent 0 invents word 0; agent 1 learns it
    assert event == {"speaker": 0, "hearer": 1, "word": 0, "success": False}
    assert inventories(game) == [[0], [0], []]
    assert (game.words, len(game.holders)) == (2, 1)

    game.interact(2, 1, streams)  # agent 2 invents word 1; agent 1 now holds two
    assert inventories(game) == [[0], [0, 1], [1]]
    assert (game.words, len(game.holders), game.peak_words, game.t_max) == (4, 2, 4, 2)

    event = game.interact(0, 1, streams)[0]  # success: both keep only word 0
    assert event["success"]
    assert inventories(game) == [[0], [0], [1]]
    assert (game.words, len(game.holders), game.finished()) == (3, 2, False)

    game.interact(0, 2, streams)
    game.interact(0, 2, streams)
    assert inventories(game) == [[0], [0], [0]]
    assert game.finished() and game.result(5).t_conv == 5


def test_counts_match_the_inventories() -> None:
    game = SpeakerHearer(20)
    streams = run_streams(1, 0, 20)
    for _ in range(300):
        first, second = streams.scheduler.choice(20, 2, replace=False)
        game.interact(int(first), int(second), streams)
        held = [w for words in inventories(game) for w in words]
        assert all(len(words) == len(set(words)) for words in inventories(game))
        assert (game.words, len(game.holders)) == (len(held), len(set(held)))


def test_run_converges_and_replays() -> None:
    logs = [io.StringIO(), io.StringIO()]
    results = [play(16, run_streams(0, 3, 16), log) for log in logs]
    assert results[0].converged and results[0] == results[1]
    assert logs[0].getvalue() == logs[1].getvalue()
    assert len(logs[0].getvalue().splitlines()) == results[0].t_conv


def test_exponent_recovers_a_power_law() -> None:
    assert exponent([10, 20, 40], [3 * n**1.5 for n in (10, 20, 40)]) == pytest.approx(1.5)


def test_checks_pass_and_fail_on_known_values() -> None:
    def means(power: float, distinct: float) -> dict:
        return {
            n: {
                "t_max": n**power,
                "t_conv": 2 * n**power,
                "peak_words": n**power,
                "peak_distinct": distinct * n,
                "early_words": 2 * (n // 50),
                "early_distinct": n // 50,
            }
            for n in (500, 1000)
        }

    assert all(c["passed"] for c in evaluate(means(1.5, 0.5)).values())
    failed = [k for k, c in evaluate(means(1.2, 0.4)).items() if not c["passed"]]
    assert failed == ["peak_distinct", "t_max_exponent", "t_conv_exponent", "peak_words_exponent"]


def test_command_line_writes_results(tmp_path, capsys) -> None:
    main(["--agents", "8", "16", "--runs", "3", "--out", str(tmp_path), "--allow-dirty"])
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert set(summary["means"]) == {"8", "16"} and "t_conv_exponent" in summary["checks"]
    assert (tmp_path / "manifest.json").exists()
