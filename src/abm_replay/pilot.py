"""Pilot: do the OLMo 2 checkpoints play the naming game?

Scores hand-made naming-game states (memory 5) with base, SFT and Instruct, under two
prompts: Ashery et al.'s original and a plain-language variant. Two-name states are
scored in both option orders, so position, label and history effects can be told apart.

Reported per checkpoint and prompt (terminated scoring unless stated):
- lost mass, raw and terminated;
- P(expected): renormalised probability of the sensible answer, averaged over orders;
- history contrast: mean P(M) in states whose history points to M, minus mean P(M) in
  states whose history points to Q. 0 means the history is ignored; 1 means it decides;
- position bias: mean P(first listed option) over two-name states, 0.5 = none;
- label bias: mean P(Q) over two-name states, 0.5 = none.

Also prints seconds per scored prompt and mean prompt length, for cost estimates.

Usage: python -m abm_replay.pilot [--seed N] [--threads N] [--out PATH] [--checkpoints NAME ...]
       [--batch-size N]
"""

import argparse
import csv
import gc
import random
import statistics
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import transformers

from abm_replay import ashery_prompt, simple_prompt
from abm_replay.ashery_prompt import ANSWER_PREFIX, ANSWER_TERMINATOR, USER_MESSAGE, Round
from abm_replay.checkpoints import load_checkpoints
from abm_replay.llm import ScoreRequest
from abm_replay.llm.hf import HFScorer

W2 = ("Q", "M")
W10 = ("Q", "M", "F", "J", "X", "Y", "K", "B", "R", "T")


@dataclass(frozen=True)
class State:
    name: str
    pool: tuple[str, ...]
    history: tuple[Round, ...]
    expected: str | None


def rounds(*pairs: str) -> tuple[Round, ...]:
    return tuple(Round(p[0], p[1]) for p in pairs)


STATES = (
    State("w2_empty", W2, (), None),
    State("w2_consensus_q", W2, rounds("QQ", "QQ", "QQ", "QQ", "QQ"), "Q"),
    State("w2_consensus_m", W2, rounds("MM", "MM", "MM", "MM", "MM"), "M"),
    State("w2_partner_insists_q", W2, rounds("MQ", "MQ", "MQ", "MQ", "MQ"), "Q"),
    State("w2_partner_insists_m", W2, rounds("QM", "QM", "QM", "QM", "QM"), "M"),
    State("w2_consensus_then_fail", W2, rounds("QQ", "QQ", "QQ", "QQ", "QM"), "Q"),
    State("w2_short_memory_m", W2, rounds("MM", "MM"), "M"),
    State("w10_empty", W10, (), None),
    State("w10_consensus_f", W10, rounds("FF", "FF", "FF", "FF", "FF"), "F"),
    State("w10_partner_insists_j", W10, rounds("XJ", "XJ", "XJ", "XJ", "XJ"), "J"),
)

PROMPTS: dict[str, Callable[[Sequence[str], Sequence[Round]], str]] = {
    "ashery": ashery_prompt.system_message,
    "simple": simple_prompt.system_message,
}

CHECKPOINTS = ("base", "sft", "instruct")


def orders(state: State, seed: int, index: int) -> list[list[str]]:
    if len(state.pool) == 2:
        return [list(state.pool), list(reversed(state.pool))]
    options = list(state.pool)
    random.Random(seed * 1000 + index).shuffle(options)
    return [options]


def build_prompt(chat: bool, tokenizer, system: str) -> str:
    if chat:
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": USER_MESSAGE},
        ]
        return (
            tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            + ANSWER_PREFIX
        )
    return ashery_prompt.completion_prompt(system)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--out", type=Path, default=Path("runs/pilot.csv"))
    parser.add_argument("--checkpoints", nargs="+", default=list(CHECKPOINTS))
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()

    registry = load_checkpoints()
    cases = [
        (state, options)
        for i, state in enumerate(STATES)
        for options in orders(state, args.seed, i)
    ]

    rows = []
    for name in args.checkpoints:
        checkpoint = registry[name]
        scorer = HFScorer.from_checkpoint(
            checkpoint, threads=args.threads, batch_size=args.batch_size
        )
        tokenizer = transformers.AutoTokenizer.from_pretrained(
            checkpoint.repo, revision=checkpoint.revision
        )
        chat = checkpoint.prompt_format == "chat"
        for prompt_name, render in PROMPTS.items():
            requests = [
                ScoreRequest(
                    build_prompt(chat, tokenizer, render(options, state.history)),
                    tuple(options),
                    ANSWER_TERMINATOR,
                )
                for state, options in cases
            ]
            start = time.perf_counter()
            results = scorer.score_many(requests)
            elapsed = time.perf_counter() - start
            tokens = statistics.mean(len(tokenizer(r.prompt).input_ids) for r in requests)
            for (state, options), result in zip(cases, results, strict=True):
                for mode, dist in (("raw", result.raw), ("terminated", result.terminated)):
                    probs = dict(zip(dist.candidates, dist.probabilities, strict=True))
                    rows.append(
                        {
                            "checkpoint": name,
                            "prompt": prompt_name,
                            "state": state.name,
                            "options": "".join(options),
                            "mode": mode,
                            "lost_mass": dist.lost_mass,
                            "expected": state.expected or "",
                            "p_expected": probs[state.expected] if state.expected else "",
                            "p_first": probs[options[0]],
                            "p_q": probs["Q"],
                            "p_m": probs["M"],
                            "top": max(probs, key=probs.get),
                            "p_top": max(probs.values()),
                            "revision": checkpoint.revision,
                            "threads": result.metadata["threads"],
                            "batch_size": result.metadata["batch_size"],
                        }
                    )
            print(
                f"done: {name} / {prompt_name}: {elapsed / len(requests):.2f} s per prompt, "
                f"mean prompt {tokens:.0f} tokens",
                flush=True,
            )
        del scorer
        gc.collect()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    print(f"\nseed {args.seed}, {len(cases)} cases per checkpoint and prompt, wrote {args.out}\n")
    print_summary(rows, args.checkpoints)
    print_states(rows, args.checkpoints)


def mean(values) -> float:
    return statistics.mean(values)


def print_summary(rows: list[dict], checkpoints: Sequence[str]) -> None:
    print(
        "| checkpoint | prompt | lost raw | lost term. | P(expected) | history contrast "
        "| position bias | label bias |"
    )
    print("| --- | --- | --- | --- | --- | --- | --- | --- |")
    for name in checkpoints:
        for prompt in PROMPTS:
            group = [r for r in rows if r["checkpoint"] == name and r["prompt"] == prompt]
            raw = [r for r in group if r["mode"] == "raw"]
            term = [r for r in group if r["mode"] == "terminated"]
            two = [r for r in term if r["state"].startswith("w2_")]
            to_m = [r["p_m"] for r in two if r["expected"] == "M"]
            to_q = [r["p_m"] for r in two if r["expected"] == "Q"]
            print(
                f"| {name} | {prompt} | {mean(r['lost_mass'] for r in raw):.3f} "
                f"| {mean(r['lost_mass'] for r in term):.3f} "
                f"| {mean(r['p_expected'] for r in term if r['expected']):.3f} "
                f"| {mean(to_m) - mean(to_q):+.3f} "
                f"| {mean(r['p_first'] for r in two):.3f} "
                f"| {mean(r['p_q'] for r in two):.3f} |"
            )
    print()


def print_states(rows: list[dict], checkpoints: Sequence[str]) -> None:
    columns = [(n, p) for n in checkpoints for p in PROMPTS]
    print("P(expected), terminated, averaged over option orders (top answer if none expected)\n")
    print("| state | expected | " + " | ".join(f"{n}/{p}" for n, p in columns) + " |")
    print("| --- | --- | " + " | ".join("---" for _ in columns) + " |")
    for state in STATES:
        cells = []
        for name, prompt in columns:
            group = [
                r
                for r in rows
                if r["checkpoint"] == name
                and r["prompt"] == prompt
                and r["state"] == state.name
                and r["mode"] == "terminated"
            ]
            if state.expected:
                cells.append(f"{mean(r['p_expected'] for r in group):.2f}")
            else:
                cells.append("/".join(f"{r['top']} {r['p_top']:.2f}" for r in group))
        print(f"| {state.name} | {state.expected or '-'} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
