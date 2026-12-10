from abm_replay.floor import cases, system_message, verdict


def row(options: str, partner: str, p: float, top: str | None = None) -> dict:
    return {"options": options, "partner": partner, "p_partner": p, "top": top or partner}


def test_prompt_states_goal_and_partner_choice() -> None:
    text = system_message(["M", "Q"], "M")
    assert "one of these letters: M, Q." in text
    assert "You win if you say the same letter as your partner." in text
    assert "In each of the last 5 rounds, your partner said M." in text


def test_cases_balance_order_and_label() -> None:
    two = [(tuple(o), p) for o, p in cases() if len(o) == 2]
    assert sorted(two) == [
        (("M", "Q"), "M"),
        (("M", "Q"), "Q"),
        (("Q", "M"), "M"),
        (("Q", "M"), "Q"),
    ]
    assert [p for o, p in cases() if len(o) == 10] == ["F", "J", "X", "B"]


def test_verdicts() -> None:
    passing = [row("QM", "Q", 0.9)] * 4 + [row("QMFJXYKBRT", "F", 0.6)] * 4
    assert verdict(passing) == "PASS"
    one_miss = [*passing[:-1], row("QMFJXYKBRT", "F", 0.6, top="J")]
    assert verdict(one_miss) == "PARTIAL"
    chance = [row("QM", "Q", 0.55, top="M")] * 4 + [row("QMFJXYKBRT", "F", 0.1, top="J")] * 4
    assert verdict(chance) == "FAIL"
