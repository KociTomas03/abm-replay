"""A minimal two-name naming game played from a policy table.

N agents; each interaction draws two distinct agents at random. Each picks a letter
from its policy, given its own last `memory` rounds and an option order drawn for that
decision, and both remember the round. A run has reached a convention when at least
95 % of the last 3·N interactions matched.

The measure is matching in every condition, so that a convention under reversed
payoffs would show that it is not driven by the payoffs.

Usage:
  python -m abm_replay.game [--policy table|prior|uniform|wsls] [--table PATH]
         [--memory 2] [--agents 24] [--runs 100] [--seed 0] [--temperature 1]
         [--max-interactions 3000] [--log-run I] [--allow-dirty] --out DIR
"""

import argparse
import csv
import hashlib
import json
import math
import statistics
from collections import Counter, deque
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import IO, Protocol

import numpy as np

from abm_replay.ashery_prompt import Round
from abm_replay.provenance import manifest, require_clean, write_manifest
from abm_replay.sampler import Streams, apply_temperature, draw, run_streams, sample
from abm_replay.states import History, memory_states, option_orders, state_key

LETTERS = ("M", "Q")
THRESHOLD = 0.95


class Policy(Protocol):
    letters: tuple[str, ...]

    def decide(self, history: History, order: tuple[str, ...]) -> tuple[Sequence[float], str]:
        """Log-probabilities of `letters`, and the cache key they come from ("" if none)."""
        ...


@dataclass(frozen=True)
class TablePolicy:
    entries: dict[tuple[str, str], tuple[tuple[float, ...], str]]
    checkpoint: str
    revision: str
    payoffs: str
    sha256: str
    letters: tuple[str, ...] = LETTERS

    @classmethod
    def load(cls, path: Path | str, memory: int) -> "TablePolicy":
        """Read an exported table; every state up to `memory` must be in it."""
        data = Path(path).read_bytes()
        rows = list(csv.DictReader(data.decode("utf-8").splitlines()))
        if not rows:
            raise ValueError(f"{path} is empty")
        sources = {(r["checkpoint"], r["revision"], r["payoffs"]) for r in rows}
        if len(sources) != 1:
            raise ValueError(f"{path} mixes several sources: {sorted(sources)}")
        prefix = "terminated_logprob_"
        letters = tuple(c.removeprefix(prefix) for c in rows[0] if c.startswith(prefix))
        orders = option_orders(letters)
        entries = {
            (r["state"], r["options"]): (
                tuple(float(r[prefix + x]) for x in letters),
                r["key"],
            )
            for r in rows
        }
        needed = [
            (state_key(history), "".join(order))
            for history in memory_states(letters, memory)
            for order in orders
        ]
        missing = [case for case in needed if case not in entries]
        if missing:
            raise ValueError(
                f"{path} lacks {len(missing)} of {len(needed)} cases, e.g. {missing[0]}"
            )
        checkpoint, revision, payoffs = sources.pop()
        digest = hashlib.sha256(data).hexdigest()
        return cls(entries, checkpoint, revision, payoffs, digest, letters)

    def decide(self, history: History, order: tuple[str, ...]) -> tuple[Sequence[float], str]:
        return self.entries[state_key(history), "".join(order)]


@dataclass(frozen=True)
class PriorPolicy:
    """The baseline: the table's distribution for an empty history, whatever happened."""

    table: TablePolicy

    @property
    def letters(self) -> tuple[str, ...]:
        return self.table.letters

    def decide(self, history: History, order: tuple[str, ...]) -> tuple[Sequence[float], str]:
        return self.table.decide((), order)


class UniformPolicy:
    letters = LETTERS

    def decide(self, history: History, order: tuple[str, ...]) -> tuple[Sequence[float], str]:
        return (math.log(0.5), math.log(0.5)), ""


class WinStayLoseRandom:
    """Positive control: keep the letter after a match, otherwise pick at random."""

    letters = LETTERS

    def decide(self, history: History, order: tuple[str, ...]) -> tuple[Sequence[float], str]:
        if history and history[-1].mine == history[-1].partner:
            return tuple(0.0 if x == history[-1].mine else -math.inf for x in self.letters), ""
        return (math.log(0.5), math.log(0.5)), ""


@dataclass(frozen=True)
class RunResult:
    converged: bool
    interactions: int
    letter: str
    letter_share: float
    match_rate: float


def play(
    policy: Policy,
    streams: Streams,
    memory: int = 2,
    max_interactions: int = 3000,
    temperature: float = 1.0,
    log: IO[str] | None = None,
) -> RunResult:
    """One run. `letter` and `letter_share` describe the matches in the last window."""
    agents = len(streams.agents)
    if agents < 2 or memory < 1:
        raise ValueError("at least two agents and a memory of one round are required")
    window = 3 * agents
    needed = math.ceil(THRESHOLD * window)
    letters = policy.letters
    orders = option_orders(letters)
    histories: list[deque[Round]] = [deque(maxlen=memory) for _ in range(agents)]
    recent: deque[str] = deque(maxlen=window)  # the matched letter, or "" for a mismatch
    matches = 0
    converged = False
    step = 0

    while step < max_interactions and not converged:
        step += 1
        first = draw(streams.scheduler, agents)
        second = draw(streams.scheduler, agents - 1)
        second += second >= first
        choices = []
        for agent, partner in ((first, second), (second, first)):
            rng = streams.agents[agent]
            order = tuple(orders[draw(rng, len(orders))])
            history = tuple(histories[agent])
            logprobs, key = policy.decide(history, order)
            probabilities = apply_temperature(logprobs, temperature)
            choice = letters[sample(probabilities, rng)]
            choices.append(choice)
            if log is not None:
                event = {
                    "step": step,
                    "agent": agent,
                    "partner": partner,
                    "state": state_key(history),
                    "order": "".join(order),
                    "key": key,
                    f"p_{letters[0]}": probabilities[0],
                    "choice": choice,
                }
                log.write(json.dumps(event, sort_keys=True) + "\n")
        a, b = choices
        histories[first].append(Round(a, b))
        histories[second].append(Round(b, a))
        if len(recent) == window:
            matches -= recent[0] != ""
        recent.append(a if a == b else "")
        matches += a == b
        converged = len(recent) == window and matches >= needed

    counts = Counter(x for x in recent if x)
    letter, count = counts.most_common(1)[0] if counts else ("", 0)
    return RunResult(
        converged=converged,
        interactions=step,
        letter=letter if converged else "",
        letter_share=count / matches if matches else 0.0,
        match_rate=matches / len(recent),
    )


def wilson(successes: int, total: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """95 % Wilson score interval for a proportion."""
    if total < 1 or not 0 <= successes <= total:
        raise ValueError("need 0 <= successes <= total and total >= 1")
    p = successes / total
    centre = p + z * z / (2 * total)
    margin = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total))
    scale = 1 + z * z / total
    return max(0.0, (centre - margin) / scale), min(1.0, (centre + margin) / scale)


def summarise(results: Sequence[RunResult], letters: Sequence[str] = LETTERS) -> dict:
    done = [r for r in results if r.converged]
    low, high = wilson(len(done), len(results))
    return {
        "runs": len(results),
        "converged": len(done),
        "converged_fraction": len(done) / len(results),
        "wilson_95": [low, high],
        "median_interactions": statistics.median(r.interactions for r in done) if done else None,
        f"share_{letters[0]}": (
            sum(r.letter == letters[0] for r in done) / len(done) if done else None
        ),
        "mean_final_match_rate": statistics.mean(r.match_rate for r in results),
    }


CONFIG_KEYS = ("policy", "payoffs", "memory", "agents", "temperature", "max_interactions")


def models_of(tables: Sequence[TablePolicy]) -> list[dict[str, str]]:
    return [{"checkpoint": t.checkpoint, "revision": t.revision} for t in tables]


def simulate(
    out: Path,
    name: str,
    table: TablePolicy | None = None,
    *,
    memory: int = 2,
    agents: int = 24,
    runs: int = 100,
    seed: int = 0,
    temperature: float = 1.0,
    max_interactions: int = 3000,
    log_run: int | None = None,
) -> dict:
    """Run a population `runs` times, write `runs.csv` and `summary.json`, return the summary."""
    policy = {
        "table": lambda: table,
        "prior": lambda: PriorPolicy(table),
        "uniform": UniformPolicy,
        "wsls": WinStayLoseRandom,
    }[name]()

    out.mkdir(parents=True, exist_ok=True)
    results = []
    for run in range(runs):
        streams = run_streams(seed, run, agents)
        options = (memory, max_interactions, temperature)
        if run == log_run:
            path = out / f"events-run{run}.jsonl"
            with path.open("w", newline="\n", encoding="utf-8") as log:
                results.append(play(policy, streams, *options, log=log))
        else:
            results.append(play(policy, streams, *options))

    with (out / "runs.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["run", *asdict(results[0])], lineterminator="\n")
        writer.writeheader()
        writer.writerows({"run": i, **asdict(r)} for i, r in enumerate(results))

    source = {}
    if table is not None:
        source = {
            "checkpoint": table.checkpoint,
            "revision": table.revision,
            "payoffs": table.payoffs,
            "table_sha256": table.sha256,
        }
    summary = {
        "policy": name,
        **source,
        "memory": memory,
        "agents": agents,
        "seed": seed,
        "temperature": float(temperature),
        "max_interactions": max_interactions,
        "numpy": np.__version__,
        **summarise(results, policy.letters),
    }
    text = json.dumps(summary, indent=2) + "\n"
    (out / "summary.json").write_text(text, encoding="utf-8", newline="\n")
    return summary


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--policy", choices=["table", "prior", "uniform", "wsls"], default="table")
    parser.add_argument("--table", type=Path, help="CSV from `abm_replay.policy export`")
    parser.add_argument("--memory", type=int, default=2)
    parser.add_argument("--agents", type=int, default=24)
    parser.add_argument("--runs", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--max-interactions", type=int, default=3000)
    parser.add_argument("--log-run", type=int, help="write the event log of this run")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--allow-dirty", action="store_true", help="run on uncommitted code")
    args = parser.parse_args(argv)
    git = require_clean(args.allow_dirty)

    table = None
    if args.policy in ("table", "prior"):
        if args.table is None:
            parser.error(f"--policy {args.policy} needs --table")
        table = TablePolicy.load(args.table, args.memory)
    summary = simulate(
        args.out,
        args.policy,
        table,
        memory=args.memory,
        agents=args.agents,
        runs=args.runs,
        seed=args.seed,
        temperature=args.temperature,
        max_interactions=args.max_interactions,
        log_run=args.log_run,
    )
    write_manifest(
        args.out,
        manifest(
            "game",
            config={k: v for k, v in summary.items() if k in CONFIG_KEYS},
            seeds={"master": args.seed, "runs": args.runs},
            models=models_of([table] if table else []),
            tables={table.checkpoint: table.sha256} if table else {},
            git=git,
        ),
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
