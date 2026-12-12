"""Policy tables: one scored distribution per naming-game memory state and option order.

`build` scores every case through the score cache, so an interrupted run resumes where
it stopped and a finished one costs nothing to repeat. `export` reads the cache only
(it loads the tokenizer for the chat format, never the model) and fails if any case
is missing.

Usage:
  python -m abm_replay.policy build --checkpoint NAME [--payoffs coordination|anti]
         [--memory N] [--limit N] [--threads N] [--batch-size N] [--cache PATH]
  python -m abm_replay.policy export --checkpoint NAME [--payoffs ...] [--memory N] [--limit N]
         [--cache PATH] --out PATH
"""

import argparse
import csv
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from abm_replay.ashery_prompt import (
    ANSWER_TERMINATOR,
    ANTI_COORDINATION,
    COORDINATION,
    USER_MESSAGE,
    Payoffs,
    system_message,
)
from abm_replay.cache import CachedScorer, ScoreStore, identity_from, request_key
from abm_replay.checkpoints import Checkpoint, load_checkpoints
from abm_replay.llm import ScoreRequest
from abm_replay.prompts import wrap
from abm_replay.states import memory_states, option_orders, state_key

PAYOFFS = {"coordination": COORDINATION, "anti": ANTI_COORDINATION}
LETTERS = ("M", "Q")
MEMORY = 5
DTYPE = "float32"


@dataclass(frozen=True)
class Case:
    state: str
    options: tuple[str, ...]
    system: str


def cases(
    letters: Sequence[str] = LETTERS, memory: int = MEMORY, payoffs: Payoffs = COORDINATION
) -> list[Case]:
    """Every state in both option orders, state-major, in a fixed order."""
    return [
        Case(state_key(history), tuple(order), system_message(order, history, memory, payoffs))
        for history in memory_states(letters, memory)
        for order in option_orders(letters)
    ]


def requests_for(cases: Sequence[Case], chat: bool, tokenizer) -> list[ScoreRequest]:
    return [
        ScoreRequest(wrap(chat, tokenizer, c.system, USER_MESSAGE), c.options, ANSWER_TERMINATOR)
        for c in cases
    ]


def checkpoint_identity(checkpoint: Checkpoint) -> dict[str, str]:
    return {"repo": checkpoint.repo, "revision": checkpoint.revision, "dtype": DTYPE}


def build(args, checkpoint: Checkpoint, selected: list[Case], tokenizer) -> None:
    from abm_replay.llm.hf import HFScorer

    requests = requests_for(selected, checkpoint.prompt_format == "chat", tokenizer)
    identity = checkpoint_identity(checkpoint)
    with ScoreStore(args.cache) as store:
        keys = {request_key(identity, r): r for r in requests}
        todo = [r for k, r in keys.items() if k not in store.get_many(keys)]
        print(f"{len(requests)} cases, {len(requests) - len(todo)} already stored", flush=True)
        if not todo:
            return
        scorer = HFScorer.from_checkpoint(checkpoint, args.threads, args.batch_size)
        if identity_from(scorer.metadata) != identity:
            raise RuntimeError(f"scorer identity {identity_from(scorer.metadata)} != {identity}")
        cached = CachedScorer(scorer, store, identity, chunk_size=args.chunk)
        start = time.perf_counter()
        for begin in range(0, len(todo), args.chunk):
            cached.score_many(todo[begin : begin + args.chunk])
            done = min(begin + args.chunk, len(todo))
            rate = (time.perf_counter() - start) / done
            left = rate * (len(todo) - done) / 3600
            print(
                f"{done}/{len(todo)} scored, {rate:.2f} s per case, ~{left:.1f} h left", flush=True
            )


def export(args, checkpoint: Checkpoint, selected: list[Case], tokenizer) -> None:
    requests = requests_for(selected, checkpoint.prompt_format == "chat", tokenizer)
    identity = checkpoint_identity(checkpoint)
    keys = [request_key(identity, r) for r in requests]
    with ScoreStore(args.cache) as store:
        found = store.get_many(dict(zip(keys, requests, strict=True)))
    missing = sum(k not in found for k in keys)
    if missing:
        sys.exit(f"{missing} of {len(keys)} cases are not in {args.cache}; run build first")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["checkpoint", "revision", "payoffs", "state", "options"]
            + [f"p_{x}" for x in LETTERS]
            + ["lost_mass"]
            + [f"raw_logprob_{x}" for x in LETTERS]
            + [f"terminated_logprob_{x}" for x in LETTERS]
            + ["key"]
        )
        for case, key in zip(selected, keys, strict=True):
            result = found[key]
            term = dict(zip(result.terminated.candidates, result.terminated.logprobs, strict=True))
            probs = dict(
                zip(result.terminated.candidates, result.terminated.probabilities, strict=True)
            )
            raw = dict(zip(result.raw.candidates, result.raw.logprobs, strict=True))
            writer.writerow(
                [
                    checkpoint.name,
                    checkpoint.revision,
                    args.payoffs,
                    case.state,
                    "".join(case.options),
                ]
                + [repr(probs[x]) for x in LETTERS]
                + [repr(result.terminated.lost_mass)]
                + [repr(raw[x]) for x in LETTERS]
                + [repr(term[x]) for x in LETTERS]
                + [key]
            )
    print(f"wrote {len(keys)} cases to {args.out}")


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("command", choices=["build", "export"])
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--payoffs", choices=list(PAYOFFS), default="coordination")
    parser.add_argument("--memory", type=int, default=MEMORY, help="rounds an agent remembers")
    parser.add_argument("--limit", type=int, help="only the first N cases")
    parser.add_argument("--cache", type=Path, default=Path("runs/cache.sqlite"))
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--chunk", type=int, default=32, help="cases stored per commit")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    if args.command == "export" and args.out is None:
        parser.error("export needs --out")

    import transformers

    checkpoint = load_checkpoints()[args.checkpoint]
    tokenizer = transformers.AutoTokenizer.from_pretrained(
        checkpoint.repo, revision=checkpoint.revision
    )
    selected = cases(memory=args.memory, payoffs=PAYOFFS[args.payoffs])[: args.limit]
    (build if args.command == "build" else export)(args, checkpoint, selected, tokenizer)


if __name__ == "__main__":
    main()
