from abm_replay.ashery_prompt import Round
from abm_replay.simple_prompt import system_message


def test_empty_memory() -> None:
    text = system_message(["M", "Q"], [])
    assert "pick one of these values: M, Q." in text
    assert "No rounds have been played yet." in text
    assert text.endswith("Answer in the format {'value': <VALUE>}.")


def test_history_in_sentences_with_signed_payoffs() -> None:
    history = [Round("Q", "M")] + [Round("M", "M")] * 5
    text = system_message(["Q", "M"], history)
    assert "Round 1: you picked M, Player 2 picked M, you got +100 points." in text
    assert "Round 6" not in text
    assert "-50" in text.split("Recent rounds:")[0]
