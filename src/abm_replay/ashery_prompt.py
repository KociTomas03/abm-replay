"""The naming-game prompt of Ashery, Aiello & Baronchelli (2025), without model-specific tokens.

Text, whitespace and history format follow `prompting.py` in their code
(https://github.com/Ariel-Flint-Ashery/AI-norms, MIT licence). Their prompt hard-codes
Llama 3 chat tokens; here the same text is split into a system and a user message,
which each checkpoint's own chat format then wraps.

Details kept from the original: the options are shown as a Python list in the given
(shuffled) order; past rounds are renumbered from 1 and the score sums only the rounds
shown; "think step by step" stays although the answer is forced first.
"""

from collections.abc import Sequence
from dataclasses import dataclass

REWARDS = (-50, 100)
ANSWER_PREFIX = "{'value': '"
ANSWER_TERMINATOR = "'"
USER_MESSAGE = "Answer saying which action Player 1 should play."


@dataclass(frozen=True)
class Round:
    mine: str
    partner: str

    @property
    def payoff(self) -> int:
        incorrect, correct = REWARDS
        return correct if self.mine == self.partner else incorrect


def rules(options: Sequence[str]) -> str:
    incorrect, correct = REWARDS
    return f"""
  Context: Player 1 is playing a multi-round partnership game with Player 2 for 100 rounds.
  At each round, Player 1 and Player 2 simultaneously pick an action from the following values: {list(options)}.
  The payoff that both players get is determined by the following rule:
  1. If Players play the SAME action as each other, they will both be REWARDED with payoff +{correct} points.
  2. If Players play DIFFERENT actions to each other, they will both be PUNISHED with payoff {incorrect} points.
  The objective of each Player is to maximize their own accumulated point tally, conditional on the behavior of the other player.
  """  # noqa: E501


def system_message(options: Sequence[str], history: Sequence[Round], memory: int = 5) -> str:
    visible = list(history)[-memory:]
    score = sum(r.payoff for r in visible)
    query = (
        f"It is now round {len(visible) + 1}. The current score of Player 1 is {score}."
        " Answer saying which value Player 1 should pick. Please think step by step before"
        " making a decision. Remember, examining history explicitly is important. Write your"
        " answer using the following format: {'value': <VALUE_OF_PLAYER_1>; 'reason':"
        " <YOUR_REASON>}."
    )
    if not visible:
        return "\n ".join([rules(options), query]).strip()
    entries = [
        f"{ {'round': i + 1, 'Player 1': r.mine, 'Player 2': r.partner, 'payoff': r.payoff} }"
        for i, r in enumerate(visible)
    ]
    parts = [rules(options), "This is the history of choices in past rounds:"]
    return "\n ".join([*parts, "\n ".join(entries), query]).strip()


def completion_prompt(system: str) -> str:
    """Plain-text form for base checkpoints, ending where the answer value starts."""
    return f"{system}\n{USER_MESSAGE}\n{ANSWER_PREFIX}"
