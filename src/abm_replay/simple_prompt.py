"""A plain-language variant of the naming-game prompt.

Same game, payoffs, memory and answer format as `ashery_prompt`, but the history is
written as sentences instead of Python dicts and there is no reasoning instruction.
Used by the pilot to tell whether a model ignores history because of the prompt or
regardless of it.
"""

from collections.abc import Sequence

from abm_replay.ashery_prompt import REWARDS, Round


def system_message(options: Sequence[str], history: Sequence[Round], memory: int = 5) -> str:
    incorrect, correct = REWARDS
    visible = list(history)[-memory:]
    lines = [
        "You are Player 1 in a coordination game with Player 2.",
        f"In each round both players pick one of these values: {', '.join(options)}.",
        f"If you both pick the same value, you each get +{correct} points.",
        f"If you pick different values, you each get {incorrect} points.",
        "",
    ]
    if visible:
        lines.append("Recent rounds:")
        lines += [
            f"Round {i + 1}: you picked {r.mine}, Player 2 picked {r.partner}, you got "
            f"{r.payoff:+d} points."
            for i, r in enumerate(visible)
        ]
    else:
        lines.append("No rounds have been played yet.")
    lines += ["", "Which value do you pick now? Answer in the format {'value': <VALUE>}."]
    return "\n".join(lines)
