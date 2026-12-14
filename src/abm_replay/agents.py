"""The agent interface of the simulation core, and the agents that play a simultaneous game.

An agent acts, then learns what happened. What it "observes" is its own state, updated
from the outcomes it is shown; it draws only from the random stream it is handed.
"""

from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Protocol

import numpy as np

from abm_replay.ashery_prompt import Round
from abm_replay.sampler import apply_temperature, draw, sample
from abm_replay.states import History, option_orders, state_key


@dataclass(frozen=True)
class Decision:
    choice: str | int
    record: Mapping = field(default_factory=dict)
    """What the event log keeps beside the choice."""


class Agent(Protocol):
    def act(self, rng: np.random.Generator) -> Decision: ...

    def update(self, outcome: object) -> None:
        """What happened in the interaction just played; its form depends on the scenario."""
        ...


class Policy(Protocol):
    letters: tuple[str, ...]

    def decide(self, history: History, order: tuple[str, ...]) -> tuple[Sequence[float], str]:
        """Log-probabilities of `letters`, and the cache key they come from ("" if none)."""
        ...


class PolicyAgent:
    """Samples from a policy given its last `memory` rounds and a drawn option order."""

    def __init__(self, policy: Policy, memory: int = 2, temperature: float = 1.0) -> None:
        if memory < 1:
            raise ValueError("a memory of at least one round is required")
        self.policy = policy
        self.temperature = temperature
        self.orders = option_orders(policy.letters)
        self.history: deque[Round] = deque(maxlen=memory)

    def act(self, rng: np.random.Generator) -> Decision:
        letters = self.policy.letters
        order = tuple(self.orders[draw(rng, len(self.orders))])
        history = tuple(self.history)
        logprobs, key = self.policy.decide(history, order)
        probabilities = apply_temperature(logprobs, self.temperature)
        choice = letters[sample(probabilities, rng)]
        record = {
            "state": state_key(history),
            "order": "".join(order),
            "key": key,
            f"p_{letters[0]}": probabilities[0],
        }
        return Decision(choice, record)

    def update(self, outcome: Round) -> None:
        self.history.append(outcome)


class CommittedAgent:
    """Always says one name."""

    def __init__(self, name: str) -> None:
        self.name = name

    def act(self, rng: np.random.Generator) -> Decision:
        return Decision(self.name)

    def update(self, outcome: Round) -> None:
        pass


class RandomAgent:
    """Picks a name uniformly, whatever happened."""

    def __init__(self, names: Sequence[str]) -> None:
        self.names = tuple(names)

    def act(self, rng: np.random.Generator) -> Decision:
        return Decision(self.names[draw(rng, len(self.names))])

    def update(self, outcome: Round) -> None:
        pass
