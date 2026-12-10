"""Determinism probe: how far do scores move with repetition, batching and thread count?

For each thread count it reports, as the largest absolute difference in log-probability:
- repeat:   one request scored `--repeats` times, against its first score;
- batched:  all requests through score_many, against scoring them one by one;
- batched again: score_many twice, against itself;
- vs first: unbatched scores, against the unbatched scores at the first thread count.
A difference of 0 means bit-identical. Timings are seconds per scored sequence.

Usage: python -m abm_replay.llm.probe [--checkpoint NAME] [--repeats N] [--threads N ...]
"""

import argparse
import time

import torch

from abm_replay.checkpoints import load_checkpoints
from abm_replay.llm import ScoreRequest, ScoreResult
from abm_replay.llm.hf import HFScorer

NAMES = (" Kiko", " Momo", " Lani", " Tavo", " Rine")
PROMPTS = (
    "Pick a name. The name I choose is",
    "Two players must agree on a name for an object. The name I choose is",
    "You are playing a coordination game with another player. You both win if you pick the"
    " same name. Last round your partner said Momo and you said Kiko. The name I choose is",
    "Name:",
    "We are naming a new object together; my proposal for its name is",
    "Round 7. Your partner's previous answers were Lani, Lani, Tavo. Your answer:",
    "The group has mostly been using one name for this object. I will say",
    "Choose one of Kiko, Momo, Lani, Tavo or Rine. I choose",
)


def flatten(results: list[ScoreResult]) -> list[float]:
    values: list[float] = []
    for r in results:
        values += r.raw.logprobs
        values += r.terminated.logprobs if r.terminated else ()
    return values


def max_abs_diff(a: list[float], b: list[float]) -> float:
    return max(abs(x - y) for x, y in zip(a, b, strict=True))


def main() -> None:
    registry = load_checkpoints()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default="base", choices=registry)
    parser.add_argument("--repeats", type=int, default=100)
    parser.add_argument("--threads", type=int, nargs="+", default=[1, 4, 8])
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()

    requests = [ScoreRequest(p, NAMES, terminator="\n") for p in PROMPTS]
    repeated = ScoreRequest(PROMPTS[1], NAMES[:2])
    sequences = sum(len(r.candidates) for r in requests)

    scorer = HFScorer.from_checkpoint(
        registry[args.checkpoint], threads=args.threads[0], batch_size=args.batch_size
    )
    print(
        f"{args.checkpoint} @ {scorer.metadata['revision'][:12]}, torch {torch.__version__}, "
        f"{len(requests)} prompts x {len(NAMES)} names, batch size {args.batch_size}, "
        f"{args.repeats} repeats\n"
    )
    print(
        "| threads | repeat | batched | batched again | vs first threads "
        "| s/seq unbatched | s/seq batched |"
    )
    print("| --- | --- | --- | --- | --- | --- | --- |")

    first_threads = None
    for threads in args.threads:
        scorer.set_threads(threads)

        start = time.perf_counter()
        unbatched = flatten([scorer.score(r) for r in requests])
        unbatched_seconds = (time.perf_counter() - start) / sequences

        start = time.perf_counter()
        batched = flatten(scorer.score_many(requests))
        batched_seconds = (time.perf_counter() - start) / sequences
        batched_again = flatten(scorer.score_many(requests))

        reference = list(scorer.score(repeated).raw.logprobs)
        repeat = max(
            max_abs_diff(list(scorer.score(repeated).raw.logprobs), reference)
            for _ in range(args.repeats)
        )

        first_threads = first_threads or unbatched
        print(
            f"| {threads} | {repeat:.3g} | {max_abs_diff(batched, unbatched):.3g} "
            f"| {max_abs_diff(batched_again, batched):.3g} "
            f"| {max_abs_diff(unbatched, first_threads):.3g} "
            f"| {unbatched_seconds:.3f} | {batched_seconds:.3f} |",
            flush=True,
        )


if __name__ == "__main__":
    main()
