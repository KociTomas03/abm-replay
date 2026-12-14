"""The minimal naming game and its reproduction check (`docs/specs/minimal-naming-game.md`).

Usage: python -m abm_replay.minimal --out DIR [--agents 128 256 512 1024 2048]
         [--runs 100] [--seed 0] [--log-run I] [--allow-dirty]
"""

import argparse
import csv
import json
import math
import statistics
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from itertools import count
from pathlib import Path
from typing import IO

import numpy as np

from abm_replay import network, scheduler
from abm_replay.agents import Decision
from abm_replay.provenance import manifest, require_clean, write_manifest
from abm_replay.sampler import Streams, draw, run_streams

SIZES = (128, 256, 512, 1024, 2048)
EXPONENT = 1.5
EXPONENT_TOLERANCE = 0.1
RELATIVE_TOLERANCE = 0.05
EARLY_DIVISOR = 50


@dataclass(frozen=True)
class Exchange:
    word: int
    spoke: bool
    success: bool


class InventoryAgent:
    def __init__(self, invent: Callable[[], int]) -> None:
        self.invent = invent
        self.words: list[int] = []

    def act(self, rng: np.random.Generator) -> Decision:
        """As speaker: the word to say, invented first if there is none."""
        if not self.words:
            self.words.append(self.invent())
        return Decision(self.words[draw(rng, len(self.words))])

    def update(self, outcome: Exchange) -> None:
        if outcome.success:
            self.words = [outcome.word]
        elif not outcome.spoke:
            self.words.append(outcome.word)


@dataclass(frozen=True)
class MinimalResult:
    converged: bool
    t_conv: int
    t_max: int
    peak_words: int
    peak_distinct: int
    early_words: int
    early_distinct: int


class SpeakerHearer:
    """The first agent of a pair speaks, the second hears."""

    def __init__(self, size: int) -> None:
        if size < 2:
            raise ValueError("at least two agents are required")
        self.size = size
        counter = count()
        self.agents = [InventoryAgent(lambda: next(counter)) for _ in range(size)]
        self.holders: Counter[int] = Counter()  # word -> number of agents that have it
        self.words = 0
        self.played = 0
        self.t_max = 0
        self.peak_words = 0
        self.peak_distinct = 0
        self.early = max(1, size // EARLY_DIVISOR)
        self.early_words = 0
        self.early_distinct = 0

    def _count(self, before: Sequence[int], after: Sequence[int]) -> None:
        self.words += len(after) - len(before)
        for word in before:
            self.holders[word] -= 1
        for word in after:
            self.holders[word] += 1
        for word in before:
            if not self.holders[word]:
                del self.holders[word]

    def interact(self, first: int, second: int, streams: Streams) -> list[dict]:
        speaker, hearer = self.agents[first], self.agents[second]
        said_before, heard_before = tuple(speaker.words), tuple(hearer.words)
        word = speaker.act(streams.agents[first]).choice
        success = word in heard_before
        speaker.update(Exchange(word, spoke=True, success=success))
        hearer.update(Exchange(word, spoke=False, success=success))
        self._count(said_before, speaker.words)
        self._count(heard_before, hearer.words)

        self.played += 1
        if self.words > self.peak_words:
            self.peak_words, self.t_max = self.words, self.played
        self.peak_distinct = max(self.peak_distinct, len(self.holders))
        if self.played == self.early:
            self.early_words, self.early_distinct = self.words, len(self.holders)
        return [{"speaker": first, "hearer": second, "word": word, "success": success}]

    def finished(self) -> bool:
        return self.words == self.size and len(self.holders) == 1

    def result(self, interactions: int) -> MinimalResult:
        return MinimalResult(
            converged=self.finished(),
            t_conv=interactions,
            t_max=self.t_max,
            peak_words=self.peak_words,
            peak_distinct=self.peak_distinct,
            early_words=self.early_words,
            early_distinct=self.early_distinct,
        )


def play(size: int, streams: Streams, log: IO[str] | None = None) -> MinimalResult:
    scenario = SpeakerHearer(size)
    limit = 100 * math.ceil(size**EXPONENT)
    emit = scheduler.jsonl(log) if log is not None else None
    steps = scheduler.run(scenario, streams, network.Complete(size), limit, emit)
    return scenario.result(steps)


def exponent(sizes: Sequence[int], values: Sequence[float]) -> float:
    """Slope of a least-squares line through (log size, log value)."""
    return statistics.linear_regression(
        [math.log(n) for n in sizes], [math.log(v) for v in values]
    ).slope


def evaluate(means: dict[int, dict[str, float]]) -> dict[str, dict]:
    """The checks of the specification, from the per-size means."""

    def close(value: float, target: float) -> bool:
        return abs(value - target) <= RELATIVE_TOLERANCE * target

    checks = {
        "peak_distinct": {
            "ratio_to_half_n": {n: m["peak_distinct"] / (n / 2) for n, m in means.items()},
            "passed": all(close(m["peak_distinct"], n / 2) for n, m in means.items()),
        },
        "early_phase": {
            "passed": all(
                close(m["early_words"], 2 * max(1, n // EARLY_DIVISOR))
                and close(m["early_distinct"], max(1, n // EARLY_DIVISOR))
                for n, m in means.items()
            )
        },
    }
    if len(means) > 1:
        for name in ("t_max", "t_conv", "peak_words"):
            slope = exponent(list(means), [m[name] for m in means.values()])
            checks[f"{name}_exponent"] = {
                "value": slope,
                "passed": abs(slope - EXPONENT) <= EXPONENT_TOLERANCE,
            }
    return checks


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--agents", type=int, nargs="+", default=list(SIZES))
    parser.add_argument("--runs", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--log-run", type=int, help="write the event log of this run, per size")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--allow-dirty", action="store_true", help="run on uncommitted code")
    args = parser.parse_args(argv)
    git = require_clean(args.allow_dirty)

    args.out.mkdir(parents=True, exist_ok=True)
    rows, means = [], {}
    for size in args.agents:
        results = []
        for run in range(args.runs):
            streams = run_streams(args.seed, run, size)
            if run == args.log_run:
                path = args.out / f"events-n{size}-run{run}.jsonl"
                with path.open("w", newline="\n", encoding="utf-8") as log:
                    results.append(play(size, streams, log))
            else:
                results.append(play(size, streams))
        rows += [{"agents": size, "run": i, **asdict(r)} for i, r in enumerate(results)]
        names = ("t_conv", "t_max", "peak_words", "peak_distinct", "early_words", "early_distinct")
        means[size] = {k: statistics.mean(getattr(r, k) for r in results) for k in names}
        means[size]["converged"] = sum(r.converged for r in results) / len(results)
        print(f"N={size}: done", flush=True)

    with (args.out / "runs.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

    summary = {
        "seed": args.seed,
        "runs": args.runs,
        "numpy": np.__version__,
        "means": means,
        "checks": evaluate(means),
    }
    text = json.dumps(summary, indent=2) + "\n"
    (args.out / "summary.json").write_text(text, encoding="utf-8", newline="\n")
    write_manifest(
        args.out,
        manifest(
            "minimal",
            config={"agents": args.agents},
            seeds={"master": args.seed, "runs": args.runs},
            git=git,
        ),
    )
    print(text, end="")


if __name__ == "__main__":
    main()
