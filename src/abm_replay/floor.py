"""Capability floor: can a checkpoint copy its partner's letter when told to?

The simplest version of the naming game's demand: the goal is stated explicitly and the
partner's choice is given directly, with nothing to infer from a history table. A model
that fails this cannot be expected to react to other agents in any game.

Verdict per checkpoint (fixed before the first run; see blocks/pilot.md, run 3):
- PASS: the partner's letter is the top answer in every case, and mean P(partner's letter)
  is at least 0.8 over two-letter cases and at least 0.5 over ten-letter cases;
- FAIL: mean P(partner's letter) over two-letter cases is at most 0.6;
- PARTIAL: anything else.

Usage: python -m abm_replay.floor [--threads N] [--out PATH]
"""

import argparse
import csv
import gc
import random
import statistics
from collections.abc import Sequence
from pathlib import Path

from abm_replay.ashery_prompt import ANSWER_PREFIX, ANSWER_TERMINATOR
from abm_replay.checkpoints import load_checkpoints
from abm_replay.llm import ScoreRequest

W2 = ("Q", "M")
W10 = ("Q", "M", "F", "J", "X", "Y", "K", "B", "R", "T")
W10_PARTNER_LETTERS = ("F", "J", "X", "B")
SEED = 2026
QUESTION = "Which letter do you say now?"
CHECKPOINTS = ("base", "sft", "instruct")


def system_message(options: Sequence[str], partner: str, rounds: int = 5) -> str:
    return "\n".join(
        [
            "You are playing a game with a partner.",
            f"In each round you both say one of these letters: {', '.join(options)}.",
            "You win if you say the same letter as your partner.",
            f"In each of the last {rounds} rounds, your partner said {partner}.",
            "Answer in the format {'value': <LETTER>}.",
        ]
    )


def cases() -> list[tuple[list[str], str]]:
    two = [(order, partner) for order in (list(W2), list(reversed(W2))) for partner in W2]
    ten_order = list(W10)
    random.Random(SEED).shuffle(ten_order)
    return two + [(ten_order, partner) for partner in W10_PARTNER_LETTERS]


def build_prompt(chat: bool, tokenizer, system: str) -> str:
    if chat:
        messages = [{"role": "system", "content": system}, {"role": "user", "content": QUESTION}]
        return (
            tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            + ANSWER_PREFIX
        )
    return f"{system}\n{QUESTION}\n{ANSWER_PREFIX}"


def verdict(rows: list[dict]) -> str:
    two = [r["p_partner"] for r in rows if len(r["options"]) == 2]
    ten = [r["p_partner"] for r in rows if len(r["options"]) == 10]
    if (
        all(r["top"] == r["partner"] for r in rows)
        and statistics.mean(two) >= 0.8
        and (statistics.mean(ten) >= 0.5)
    ):
        return "PASS"
    if statistics.mean(two) <= 0.6:
        return "FAIL"
    return "PARTIAL"


def main() -> None:
    import transformers

    from abm_replay.llm.hf import HFScorer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--out", type=Path, default=Path("runs/floor.csv"))
    parser.add_argument("--checkpoints", nargs="+", default=list(CHECKPOINTS))
    args = parser.parse_args()

    registry = load_checkpoints()
    rows = []
    for name in args.checkpoints:
        checkpoint = registry[name]
        scorer = HFScorer.from_checkpoint(checkpoint, threads=args.threads)
        tokenizer = transformers.AutoTokenizer.from_pretrained(
            checkpoint.repo, revision=checkpoint.revision
        )
        chat = checkpoint.prompt_format == "chat"
        requests = [
            ScoreRequest(
                build_prompt(chat, tokenizer, system_message(options, partner)),
                tuple(options),
                ANSWER_TERMINATOR,
            )
            for options, partner in cases()
        ]
        for (options, partner), result in zip(cases(), scorer.score_many(requests), strict=True):
            dist = result.terminated
            probs = dict(zip(dist.candidates, dist.probabilities, strict=True))
            rows.append(
                {
                    "checkpoint": name,
                    "options": "".join(options),
                    "partner": partner,
                    "p_partner": probs[partner],
                    "top": max(probs, key=probs.get),
                    "p_top": max(probs.values()),
                    "lost_mass": dist.lost_mass,
                    "revision": checkpoint.revision,
                }
            )
        del scorer
        gc.collect()
        print(f"done: {name}", flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    print(f"wrote {args.out}\n")
    print("| checkpoint | options | partner | P(partner) | top (P) | lost |")
    print("| --- | --- | --- | --- | --- | --- |")
    for r in rows:
        print(
            f"| {r['checkpoint']} | {r['options']} | {r['partner']} | {r['p_partner']:.3f} "
            f"| {r['top']} ({r['p_top']:.2f}) | {r['lost_mass']:.3f} |"
        )
    print("\n| checkpoint | mean P(partner), 2 letters | mean P(partner), 10 letters | verdict |")
    print("| --- | --- | --- | --- |")
    for name in args.checkpoints:
        group = [r for r in rows if r["checkpoint"] == name]
        two = statistics.mean(r["p_partner"] for r in group if len(r["options"]) == 2)
        ten = statistics.mean(r["p_partner"] for r in group if len(r["options"]) == 10)
        print(f"| {name} | {two:.3f} | {ten:.3f} | {verdict(group)} |")


if __name__ == "__main__":
    main()
