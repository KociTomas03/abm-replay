import io
import json

import pytest
from test_game import follows_partner, write_table

from abm_replay import network, scheduler
from abm_replay.agents import CommittedAgent, PolicyAgent, RandomAgent
from abm_replay.game import TablePolicy, WinStayLoseRandom, main, play
from abm_replay.sampler import run_streams
from abm_replay.scenarios import Convention


def pairs(name: str, seed: int, n: int = 200) -> list[tuple[int, int]]:
    streams = run_streams(seed, 0, 12)
    graph = network.build(name, 12, streams.network_seed)
    return [graph.pair(streams.scheduler) for _ in range(n)]


@pytest.mark.parametrize("name", network.NETWORKS)
def test_same_seed_gives_the_same_pairs(name: str) -> None:
    assert pairs(name, 3) == pairs(name, 3)
    assert pairs(name, 3) != pairs(name, 4)
    assert all(a != b and 0 <= a < 12 and 0 <= b < 12 for a, b in pairs(name, 3))


def test_ring_pairs_are_neighbours() -> None:
    assert {(a - b) % 12 for a, b in pairs("ring", 0)} == {1, 11}


def test_small_world_depends_on_its_seed() -> None:
    assert network.build("small-world", 24, 1) != network.build("small-world", 24, 2)


def test_unknown_network_is_rejected() -> None:
    with pytest.raises(ValueError, match="unknown network"):
        network.build("star", 5)


def test_random_agents_run_to_the_step_limit() -> None:
    scenario = Convention([RandomAgent("MQ") for _ in range(8)])
    events: list[dict] = []
    streams = run_streams(0, 0, 8)
    steps = scheduler.run(scenario, streams, network.Complete(8), 50, events.append)
    assert steps == 50 and len(events) == 100
    assert {e["choice"] for e in events} == {"M", "Q"}
    assert not scenario.result(steps).converged


def test_run_stops_when_the_condition_is_met() -> None:
    scenario = Convention([CommittedAgent("Q") for _ in range(4)])
    steps = scheduler.run(scenario, run_streams(0, 0, 4), network.Complete(4), 1000)
    result = scenario.result(steps)
    assert steps == 12 and result.converged and result.letter == "Q"


def test_mixed_population_completes(tmp_path) -> None:
    write_table(tmp_path / "table.csv", p_m=follows_partner)
    table = TablePolicy.load(tmp_path / "table.csv", memory=2)
    agents = [PolicyAgent(table) for _ in range(4)]
    agents += [PolicyAgent(WinStayLoseRandom()) for _ in range(4)]
    agents += [CommittedAgent("Q"), CommittedAgent("Q")]
    events: list[dict] = []
    scenario = Convention(agents)
    steps = scheduler.run(
        scenario, run_streams(1, 0, 10), network.Complete(10), 2000, events.append
    )
    assert {e["agent"] for e in events} == set(range(10))
    assert all(e["choice"] == "Q" for e in events if e["agent"] >= 8)
    assert scenario.result(steps).interactions == steps


def test_committed_minority_appears_in_the_log_and_the_summary(tmp_path, capsys) -> None:
    write_table(tmp_path / "table.csv")
    arguments = ["--table", str(tmp_path / "table.csv"), "--runs", "3", "--log-run", "0"]
    arguments += ["--committed", "4", "--network", "ring", "--allow-dirty"]
    main([*arguments, "--out", str(tmp_path)])
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert summary["committed"] == ["Q"] * 4 and summary["network"] == "ring"
    events = [json.loads(x) for x in (tmp_path / "events-run0.jsonl").read_text().splitlines()]
    assert all(e["choice"] == "Q" for e in events if e["agent"] >= 20)


def test_log_is_replayed_on_every_network(tmp_path) -> None:
    for name in network.NETWORKS:
        logs = [io.StringIO(), io.StringIO()]
        for log in logs:
            play(WinStayLoseRandom(), run_streams(2, 1, 10), log=log, topology=name)
        assert logs[0].getvalue() == logs[1].getvalue()
