"""Who can meet whom. Every pair is drawn from the run's scheduler stream."""

from dataclasses import dataclass
from typing import Protocol

import networkx as nx
import numpy as np

from abm_replay.sampler import draw

NETWORKS = ("complete", "ring", "small-world")


class Network(Protocol):
    def pair(self, rng: np.random.Generator) -> tuple[int, int]: ...


@dataclass(frozen=True)
class Complete:
    """Everyone can meet everyone; no edge list is needed."""

    agents: int

    def pair(self, rng: np.random.Generator) -> tuple[int, int]:
        first = draw(rng, self.agents)
        second = draw(rng, self.agents - 1)
        return first, second + (second >= first)


@dataclass(frozen=True)
class Graph:
    """A uniformly drawn edge, in a drawn direction."""

    edges: tuple[tuple[int, int], ...]

    def pair(self, rng: np.random.Generator) -> tuple[int, int]:
        a, b = self.edges[draw(rng, len(self.edges))]
        return (b, a) if draw(rng, 2) else (a, b)


def build(name: str, agents: int, seed: int = 0, degree: int = 4, rewire: float = 0.1) -> Network:
    """`seed` matters for the small world only (Watts-Strogatz, kept connected)."""
    if agents < 2:
        raise ValueError("at least two agents are required")
    if name == "complete":
        return Complete(agents)
    if name == "ring":
        graph = nx.cycle_graph(agents)
    elif name == "small-world":
        graph = nx.connected_watts_strogatz_graph(agents, degree, rewire, seed=seed)
    else:
        raise ValueError(f"unknown network {name!r}; choose from {NETWORKS}")
    return Graph(tuple(sorted(tuple(sorted(edge)) for edge in graph.edges)))
