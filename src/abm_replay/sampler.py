"""Seeded sampling of actions from stored log-probabilities.

Seed hierarchy (numpy `SeedSequence`): master seed -> run -> one scheduler stream and
one stream per agent, plus a seed for a random network. A stream depends only on
(master seed, run index, position), so adding runs or reordering work does not change the
draws of an existing run. Only `Generator.random()` is used: results rest on PCG64's
uniforms, not on numpy's higher-level sampling methods.
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Streams:
    scheduler: np.random.Generator
    agents: tuple[np.random.Generator, ...]
    network_seed: int = 0


def run_streams(master_seed: int, run_index: int, agents: int) -> Streams:
    if run_index < 0 or agents < 1:
        raise ValueError("run_index must be >= 0 and agents >= 1")
    run = np.random.SeedSequence(master_seed, spawn_key=(run_index,))
    *players, network = run.spawn(agents + 2)
    scheduler, *rest = (np.random.Generator(np.random.PCG64(s)) for s in players)
    return Streams(scheduler, tuple(rest), int(network.generate_state(1)[0]))


def apply_temperature(logprobs: Sequence[float], temperature: float) -> tuple[float, ...]:
    """p proportional to exp(logprob / temperature); 0 means argmax (ties: the first)."""
    if not logprobs:
        raise ValueError("at least one log-probability is required")
    if temperature < 0:
        raise ValueError("temperature must be >= 0")
    peak = max(logprobs)
    if temperature == 0:
        best = logprobs.index(peak)
        return tuple(1.0 if i == best else 0.0 for i in range(len(logprobs)))
    weights = [math.exp((v - peak) / temperature) for v in logprobs]
    total = sum(weights)
    return tuple(w / total for w in weights)


def draw(rng: np.random.Generator, size: int) -> int:
    """A uniform integer in [0, size), from one uniform."""
    return int(rng.random() * size)


def sample(probabilities: Sequence[float], rng: np.random.Generator) -> int:
    """Index drawn from `probabilities` by inverting the cumulative sum of one uniform."""
    u = rng.random() * sum(probabilities)
    cumulative = 0.0
    for i, p in enumerate(probabilities):
        cumulative += p
        if u < cumulative:
            return i
    return max(i for i, p in enumerate(probabilities) if p > 0)
