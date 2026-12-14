import csv
import io
import json
import math

import pytest

from abm_replay.ashery_prompt import Round
from abm_replay.game import (
    MemoryRule,
    PriorPolicy,
    TablePolicy,
    UniformPolicy,
    WinStayLoseRandom,
    main,
    play,
    wilson,
)
from abm_replay.sampler import run_streams
from abm_replay.states import memory_states, option_orders, state_key

COLUMNS = [
    "checkpoint",
    "revision",
    "payoffs",
    "state",
    "options",
    "terminated_logprob_M",
    "terminated_logprob_Q",
    "key",
]


def write_table(
    path, memory: int = 2, skip: int = 0, p_m=lambda history: 0.5, letters=("M", "Q")
) -> None:
    rows = []
    columns = [c.replace("_M", f"_{letters[0]}").replace("_Q", f"_{letters[1]}") for c in COLUMNS]
    for history in memory_states(letters, memory):
        for order in option_orders(letters):
            p = p_m(history)
            key = f"key-{state_key(history)}-{''.join(order)}"
            values = [math.log(p), math.log(1 - p)]
            rows.append(
                ["toy", "r1", "coordination", state_key(history), "".join(order), *values, key]
            )
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(columns)
        writer.writerows(rows[skip:])


def follows_partner(history) -> float:
    if not history:
        return 0.5
    return 0.98 if history[-1].partner == "M" else 0.02


class Recorder:
    letters = ("M", "Q")

    def __init__(self) -> None:
        self.longest = 0

    def decide(self, history, order):
        self.longest = max(self.longest, len(history))
        return UniformPolicy().decide(history, order)


def test_win_stay_lose_random_reaches_a_convention() -> None:
    results = [play(WinStayLoseRandom(), run_streams(0, run, 24)) for run in range(20)]
    assert all(r.converged and r.letter in ("M", "Q") for r in results)
    assert all(r.match_rate >= 0.95 and r.letter_share > 0.9 for r in results)


def test_uniform_choice_reaches_none() -> None:
    results = [play(UniformPolicy(), run_streams(0, run, 24)) for run in range(20)]
    assert not any(r.converged for r in results)
    assert all(r.interactions == 3000 and r.letter == "" for r in results)


def test_win_stay_keeps_a_matched_letter() -> None:
    policy = WinStayLoseRandom()
    assert policy.decide((Round("Q", "Q"),), ("M", "Q"))[0] == (-math.inf, 0.0)
    assert policy.decide((Round("Q", "M"),), ("M", "Q"))[0] == (math.log(0.5), math.log(0.5))


def test_histories_never_exceed_the_memory() -> None:
    recorder = Recorder()
    play(recorder, run_streams(0, 0, 6), memory=2, max_interactions=200)
    assert recorder.longest == 2


def test_same_seed_and_table_give_identical_log_and_results(tmp_path) -> None:
    write_table(tmp_path / "table.csv", p_m=follows_partner)
    table = TablePolicy.load(tmp_path / "table.csv", memory=2)
    logs, results = [], []
    for _ in range(2):
        log = io.StringIO()
        results.append(play(table, run_streams(5, 1, 8), log=log))
        logs.append(log.getvalue())
    assert results[0] == results[1]
    assert logs[0] == logs[1]
    events = [json.loads(line) for line in logs[0].splitlines()]
    assert len(events) == 2 * results[0].interactions
    assert events[0]["key"] == f"key--{events[0]['order']}"


def test_command_line_output_is_byte_identical(tmp_path, capsys) -> None:
    write_table(tmp_path / "table.csv", p_m=follows_partner)
    for out in ("a", "b"):
        arguments = ["--table", str(tmp_path / "table.csv"), "--runs", "5", "--log-run", "2"]
        arguments.append("--allow-dirty")
        main([*arguments, "--out", str(tmp_path / out)])
    for name in ("runs.csv", "summary.json", "events-run2.jsonl"):
        assert (tmp_path / "a" / name).read_bytes() == (tmp_path / "b" / name).read_bytes()
    summary = json.loads((tmp_path / "a" / "summary.json").read_text())
    assert summary["checkpoint"] == "toy" and summary["runs"] == 5


def test_prior_baseline_ignores_history(tmp_path) -> None:
    write_table(tmp_path / "table.csv", p_m=follows_partner)
    table = TablePolicy.load(tmp_path / "table.csv", memory=2)
    history = (Round("Q", "Q"), Round("Q", "Q"))
    assert PriorPolicy(table).decide(history, ("M", "Q")) == table.decide((), ("M", "Q"))


def test_longer_table_serves_a_shorter_memory(tmp_path) -> None:
    write_table(tmp_path / "table.csv", memory=3)
    TablePolicy.load(tmp_path / "table.csv", memory=2)


def test_table_with_a_missing_case_is_rejected(tmp_path) -> None:
    write_table(tmp_path / "table.csv", skip=1)
    with pytest.raises(ValueError, match="lacks 1 of 42"):
        TablePolicy.load(tmp_path / "table.csv", memory=2)


def test_wilson_interval_matches_known_values() -> None:
    assert wilson(0, 100) == pytest.approx((0.0, 0.0370), abs=1e-4)
    assert wilson(90, 100) == pytest.approx((0.8256, 0.9448), abs=1e-4)


def test_table_names_set_the_letters_of_the_game(tmp_path) -> None:
    write_table(tmp_path / "table.csv", p_m=lambda history: 0.98, letters=("F", "J"))
    table = TablePolicy.load(tmp_path / "table.csv", memory=2)
    assert table.letters == ("F", "J")
    result = play(table, run_streams(0, 0, 24))
    assert result.converged and result.letter == "F"


@pytest.mark.parametrize(
    ("rounds", "expected"),
    [
        ([], (0.5, 0.5)),
        (["MQ", "QM"], (0.5, 0.5)),
        (["QQ", "MQ"], (0.0, 1.0)),
        (["QQ", "MM"], (0.5, 0.5)),
        (["MM", "QQ", "MM"], (1.0, 0.0)),
    ],
)
def test_memory_rule_follows_the_most_successful_name(rounds, expected) -> None:
    history = tuple(Round(r[0], r[1]) for r in rounds)
    logprobs, _ = MemoryRule().decide(history, ("M", "Q"))
    assert [math.exp(x) for x in logprobs] == pytest.approx(expected)


def test_memory_rule_plays_the_game() -> None:
    result = play(MemoryRule(), run_streams(0, 0, 6), max_interactions=50)
    assert 0 < result.interactions <= 50
