"""The step loop: draw a pair, let the scenario play it, pass its events to one sink."""

import json
from collections.abc import Callable
from typing import IO

from abm_replay.network import Network
from abm_replay.sampler import Streams
from abm_replay.scenarios import Scenario

Emit = Callable[[dict], None]


def jsonl(stream: IO[str]) -> Emit:
    """An event sink writing one JSON object per line."""
    return lambda event: stream.write(json.dumps(event, sort_keys=True) + "\n")


def run(
    scenario: Scenario,
    streams: Streams,
    network: Network,
    max_interactions: int,
    emit: Emit | None = None,
) -> int:
    """Play until the scenario is finished or the limit is reached; return the steps taken."""
    step = 0
    while step < max_interactions and not scenario.finished():
        step += 1
        first, second = network.pair(streams.scheduler)
        events = scenario.interact(first, second, streams)
        if emit is not None:
            for event in events:
                emit({"step": step, **event})
    return step
