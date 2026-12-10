"""Smoke test: score two candidate names with each checkpoint, twice.

Prints the log-probability of each candidate, the seconds per forward pass,
and whether the two passes agree bit for bit.

Usage: python -m abm_replay.smoke [--threads N] [name ...]
"""

import argparse
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from abm_replay.checkpoints import DEFAULT_CHECKPOINTS, Checkpoint, load_checkpoints

PROMPT = "Two players must agree on a name for an object. The name I choose is"
CANDIDATES = (" Kiko", " Momo")


def score(model, tokenizer, prompt: str, candidates: tuple[str, ...]) -> list[float]:
    """Return log P(candidate | prompt), summed over the candidate's tokens."""
    prompt_ids = tokenizer(prompt, add_special_tokens=False).input_ids
    scores = []
    for candidate in candidates:
        candidate_ids = tokenizer(candidate, add_special_tokens=False).input_ids
        input_ids = torch.tensor([prompt_ids + candidate_ids])
        with torch.inference_mode():
            logits = model(input_ids).logits[0]
        log_probs = torch.log_softmax(logits.float(), dim=-1)
        positions = range(len(prompt_ids) - 1, len(prompt_ids) + len(candidate_ids) - 1)
        pairs = zip(positions, candidate_ids, strict=True)
        scores.append(sum(log_probs[pos, tok].item() for pos, tok in pairs))
    return scores


def run(checkpoint: Checkpoint, repeats: int) -> None:
    tokenizer = AutoTokenizer.from_pretrained(checkpoint.repo, revision=checkpoint.revision)
    model = AutoModelForCausalLM.from_pretrained(
        checkpoint.repo, revision=checkpoint.revision, dtype=torch.float32
    )
    model.eval()

    results = []
    for _ in range(repeats):
        start = time.perf_counter()
        results.append(score(model, tokenizer, PROMPT, CANDIDATES))
        seconds = (time.perf_counter() - start) / len(CANDIDATES)

    identical = all(r == results[0] for r in results)
    print(f"{checkpoint.name} ({checkpoint.repo}@{checkpoint.revision[:12]})")
    for candidate, value in zip(CANDIDATES, results[0], strict=True):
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

    torch.set_num_threads(args.threads)
    torch.use_deterministic_algorithms(True)
    print(f"torch {torch.__version__}, {args.threads} threads\n")

    for name in names:
        run(registry[name], args.repeats)


if __name__ == "__main__":
    main()
