"""Every memory state of the two-name naming game, in a fixed order.

A state is an agent's visible history: 0 to `memory` rounds of (own name, partner's
name). The prompt depends on nothing else (the score is summed over the visible
rounds), so scoring every state once gives the agent's complete policy.
"""

import itertools
from collections.abc import Sequence

from abm_replay.ashery_prompt import Round

History = tuple[Round, ...]


def memory_states(letters: Sequence[str] = ("M", "Q"), memory: int = 5) -> list[History]:
    """All histories of length 0..memory, ordered by length, then lexicographically."""
    if len(set(letters)) != len(letters) or not letters:
        raise ValueError(f"letters must be unique and non-empty: {letters}")
    pairs = [Round(mine, partner) for mine in sorted(letters) for partner in sorted(letters)]
    return [
        tuple(rounds)
        for length in range(memory + 1)
        for rounds in itertools.product(pairs, repeat=length)
    ]


def option_orders(letters: Sequence[str]) -> list[list[str]]:
    """Both presentation orders; only two-name games are supported."""
    if len(letters) != 2:
        raise ValueError("option orders are defined for two names only")
    return [list(letters), list(reversed(letters))]


def state_key(history: Sequence[Round]) -> str:
    return ".".join(r.mine + r.partner for r in history)


def parse_state_key(key: str) -> History:
    if not key:
        return ()
    rounds = key.split(".")
    if any(len(r) != 2 for r in rounds):
        raise ValueError(f"not a state key: {key!r}")
    return tuple(Round(r[0], r[1]) for r in rounds)
