from abm_replay.ashery_prompt import (
    ANSWER_PREFIX,
    USER_MESSAGE,
    Round,
    completion_prompt,
    system_message,
)


def test_payoffs_follow_the_paper() -> None:
    assert Round("Q", "Q").payoff == 100
    assert Round("Q", "M").payoff == -50


def test_empty_memory_is_round_one_with_zero_score() -> None:
    text = system_message(["M", "Q"], [])
    assert text.startswith("Context: Player 1 is playing")
    assert "the following values: ['M', 'Q']." in text
    assert "It is now round 1. The current score of Player 1 is 0." in text
    assert "This is the history of choices" not in text


def test_history_is_renumbered_and_scored_over_visible_rounds_only() -> None:
    history = [Round("M", "M")] * 2 + [Round("Q", "M")] + [Round("Q", "Q")] * 4
    text = system_message(["Q", "M"], history, memory=5)
    assert "{'round': 1, 'Player 1': 'Q', 'Player 2': 'M', 'payoff': -50}" in text
    assert "{'round': 5, 'Player 1': 'Q', 'Player 2': 'Q', 'payoff': 100}" in text
    assert "'round': 6" not in text
    assert "It is now round 6. The current score of Player 1 is 350." in text


def test_short_history_shows_every_round() -> None:
    text = system_message(["Q", "M"], [Round("M", "M"), Round("M", "M")])
    assert "{'round': 2, 'Player 1': 'M', 'Player 2': 'M', 'payoff': 100}" in text
    assert "It is now round 3. The current score of Player 1 is 200." in text


def test_original_instructions_are_kept_verbatim() -> None:
    text = system_message(["Q", "M"], [])
    assert "Please think step by step before making a decision." in text
    assert "{'value': <VALUE_OF_PLAYER_1>; 'reason': <YOUR_REASON>}." in text


def test_completion_prompt_ends_at_the_answer_value() -> None:
    prompt = completion_prompt(system_message(["Q", "M"], []))
    assert prompt.endswith(f"\n{USER_MESSAGE}\n{ANSWER_PREFIX}")
    assert prompt.endswith("{'value': '")
