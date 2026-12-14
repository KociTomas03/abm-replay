"""Scenarios: what happens when two agents meet, when a run is over, and what it measured."""

import math
from collections import Counter, deque
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

from abm_replay.agents import Agent
from abm_replay.ashery_prompt import Round
from abm_replay.sampler import Streams

THRESHOLD = 0.95


class Scenario(Protocol):
    size: int
    """Number of agents."""

    def interact(self, first: int, second: int, streams: Streams) -> list[dict]:
        """Play one interaction and return its events."""
        ...

    def finished(self) -> bool: ...

    def result(self, interactions: int): ...


@dataclass(frozen=True)
class RunResult:
    converged: bool
    interactions: int
    letter: str
    letter_share: float
    match_rate: float


class Convention:
    """Both agents choose a name at once, then each sees the other's.

    A convention is reached when at least 95 % of the last 3·N interactions matched.
    The measure is matching whatever the payoffs, so that a convention under reversed
    payoffs would show that it is not driven by them.
    """

    def __init__(self, agents: Sequence[Agent]) -> None:
        if len(agents) < 2:
            raise ValueError("at least two agents are required")
        self.agents = list(agents)
        self.size = len(self.agents)
        self.window = 3 * self.size
        self.needed = math.ceil(THRESHOLD * self.window)
        self.recent: deque[str] = deque(maxlen=self.window)  # matched name, "" for a mismatch
        self.matches = 0

    def interact(self, first: int, second: int, streams: Streams) -> list[dict]:
        pair = ((first, second), (second, first))
        decisions = [self.agents[a].act(streams.agents[a]) for a, _ in pair]
        a, b = (d.choice for d in decisions)
        self.agents[first].update(Round(a, b))
        self.agents[second].update(Round(b, a))
        if len(self.recent) == self.window:
            self.matches -= self.recent[0] != ""
        self.recent.append(a if a == b else "")
        self.matches += a == b
        return [
            {"agent": agent, "partner": partner, **d.record, "choice": d.choice}
            for (agent, partner), d in zip(pair, decisions, strict=True)
        ]

    def finished(self) -> bool:
        return len(self.recent) == self.window and self.matches >= self.needed

    def result(self, interactions: int) -> RunResult:
        """`letter` and `letter_share` describe the matches in the last window."""
        converged = self.finished()
        counts = Counter(x for x in self.recent if x)
        letter, count = counts.most_common(1)[0] if counts else ("", 0)
        return RunResult(
            converged=converged,
            interactions=interactions,
            letter=letter if converged else "",
            letter_share=count / self.matches if self.matches else 0.0,
            match_rate=self.matches / len(self.recent) if self.recent else 0.0,
        )
