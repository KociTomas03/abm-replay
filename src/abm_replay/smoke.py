"""Smoke test: score two candidate names with each checkpoint, twice.

Prints the raw log-probability of each candidate, the seconds per forward pass,
and whether the passes agree bit for bit.

Usage: python -m abm_replay.smoke [--threads N] [--repeats N] [name ...]
"""

import argparse
import time

import torch

from abm_replay.checkpoints import DEFAULT_CHECKPOINTS, Checkpoint, load_checkpoints
from abm_replay.llm import ScoreRequest
from abm_replay.llm.hf import HFScorer

REQUEST = ScoreRequest(
    prompt="Two players must agree on a name for an object. The name I choose is",
    candidates=(" Kiko", " Momo"),
)


def run(checkpoint: Checkpoint, threads: int, repeats: int) -> None:
    scorer = HFScorer.from_checkpoint(checkpoint, threads=threads)

    results = []
    for _ in range(repeats):
        start = time.perf_counter()
        results.append(scorer.score(REQUEST).raw.logprobs)
        seconds = (time.perf_counter() - start) / len(REQUEST.candidates)

    identical = all(r == results[0] for r in results)
    print(f"{checkpoint.name} ({checkpoint.repo}@{checkpoint.revision[:12]})")
    for candidate, value in zip(REQUEST.candidates, results[0], strict=True):
        print(f"  log P({candidate!r}) = {value:.10f}")
    print(f"  seconds per pass: {seconds:.3f}")
    print(f"  {repeats} passes identical: {identical}")


def main() -> None:
    registry = load_checkpoints()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="*", choices=registry)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--repeats", type=int, default=2)
    args = parser.parse_args()
    names = args.names or list(DEFAULT_CHECKPOINTS)

    print(f"torch {torch.__version__}, {args.threads} threads\n")
    for name in names:
        run(registry[name], args.threads, args.repeats)


if __name__ == "__main__":
    main()
