"""A minimal two-name naming game played from a policy table.

The command line over the simulation core: `agents` (who plays), `network` (who can
meet), `scenarios` (what a meeting is and when a run is over), `scheduler` (the loop).
N agents; each picks a letter from its policy, given its own last `memory` rounds and
an option order drawn for that decision, and both remember the round.

Usage:
  python -m abm_replay.game [--policy table|prior|uniform|wsls|memory-rule]
         [--table PATH]
         [--memory 2] [--agents 24] [--runs 100] [--seed 0] [--temperature 1]
         [--max-interactions 3000] [--log-run I] [--network complete|ring|small-world]
         [--committed K] [--committed-name X] [--allow-dirty] --out DIR
"""

import argparse
import csv
import hashlib
import json
import math
import statistics
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import IO

import numpy as np

from abm_replay import network, scheduler
from abm_replay.agents import Agent, CommittedAgent, Policy, PolicyAgent
from abm_replay.provenance import manifest, require_clean, write_manifest
from abm_replay.sampler import Streams, run_streams
from abm_replay.scenarios import Convention, RunResult
from abm_replay.states import History, memory_states, option_orders, state_key

LETTERS = ("M", "Q")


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


class MemoryRule:
    """Say the name that matched most often in the remembered rounds.

    A tie, including no match at all, is broken at random. Failed rounds carry no
    information: unlike win-stay, one failure does not make the agent drop a name.
    """

    letters = LETTERS

    def decide(self, history: History, order: tuple[str, ...]) -> tuple[Sequence[float], str]:
        wins = [sum(r.mine == r.partner == x for r in history) for x in self.letters]
        best = max(wins)
        leaders = wins.count(best)
        return tuple(-math.log(leaders) if w == best else -math.inf for w in wins), ""


def play(
    policy: Policy,
    streams: Streams,
    memory: int = 2,
    max_interactions: int = 3000,
    temperature: float = 1.0,
    log: IO[str] | None = None,
    topology: str = "complete",
    committed: Sequence[str] = (),
) -> RunResult:
    """One run. The last `len(committed)` agents always say their name; the rest follow
    the policy."""
    size = len(streams.agents)
    agents: list[Agent] = [
        PolicyAgent(policy, memory, temperature) for _ in range(size - len(committed))
    ]
    agents += [CommittedAgent(name) for name in committed]
    scenario = Convention(agents)
    pairs = network.build(topology, size, streams.network_seed)
    emit = scheduler.jsonl(log) if log is not None else None
    steps = scheduler.run(scenario, streams, pairs, max_interactions, emit)
    return scenario.result(steps)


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


CONFIG_KEYS = (
    "policy",
    "payoffs",
    "memory",
    "agents",
    "temperature",
    "max_interactions",
    "network",
    "committed",
)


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
    topology: str = "complete",
    committed: Sequence[str] = (),
) -> dict:
    """Run a population `runs` times, write `runs.csv` and `summary.json`, return the summary."""
    policy = {
        "table": lambda: table,
        "prior": lambda: PriorPolicy(table),
        "uniform": UniformPolicy,
        "wsls": WinStayLoseRandom,
        "memory-rule": MemoryRule,
    }[name]()

    if len(committed) >= agents or set(committed) - set(policy.letters):
        raise ValueError(f"committed agents must be a minority saying one of {policy.letters}")

    out.mkdir(parents=True, exist_ok=True)
    results = []
    for run in range(runs):
        streams = run_streams(seed, run, agents)
        options = {
            "memory": memory,
            "max_interactions": max_interactions,
            "temperature": temperature,
            "topology": topology,
            "committed": committed,
        }
        if run == log_run:
            path = out / f"events-run{run}.jsonl"
            with path.open("w", newline="\n", encoding="utf-8") as log:
                results.append(play(policy, streams, log=log, **options))
        else:
            results.append(play(policy, streams, **options))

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
        **({"network": topology} if topology != "complete" else {}),
        **({"committed": list(committed)} if committed else {}),
        **summarise(results, policy.letters),
    }
    text = json.dumps(summary, indent=2) + "\n"
    (out / "summary.json").write_text(text, encoding="utf-8", newline="\n")
    return summary


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument(
        "--policy", choices=["table", "prior", "uniform", "wsls", "memory-rule"], default="table"
    )
    parser.add_argument("--table", type=Path, help="CSV from `abm_replay.policy export`")
    parser.add_argument("--memory", type=int, default=2)
    parser.add_argument("--agents", type=int, default=24)
    parser.add_argument("--runs", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--max-interactions", type=int, default=3000)
    parser.add_argument("--log-run", type=int, help="write the event log of this run")
    parser.add_argument("--network", choices=network.NETWORKS, default="complete")
    parser.add_argument("--committed", type=int, default=0, help="how many agents are committed")
    parser.add_argument("--committed-name", help="the name they say; default: the second one")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--allow-dirty", action="store_true", help="run on uncommitted code")
    args = parser.parse_args(argv)
    git = require_clean(args.allow_dirty)

    table = None
    if args.policy in ("table", "prior"):
        if args.table is None:
            parser.error(f"--policy {args.policy} needs --table")
        table = TablePolicy.load(args.table, args.memory)
    committed = ()
    if args.committed:
        letters = table.letters if table else LETTERS
        committed = (args.committed_name or letters[1],) * args.committed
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
        topology=args.network,
        committed=committed,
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
