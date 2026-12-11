import pytest

from abm_replay.ashery_prompt import Round, system_message
from abm_replay.states import memory_states, option_orders, parse_state_key, state_key


def test_two_names_and_memory_five_give_1365_states() -> None:
    states = memory_states(("M", "Q"), memory=5)
    assert len(states) == sum(4**k for k in range(6)) == 1365
    assert len(set(states)) == len(states)


def test_order_is_by_length_then_lexicographic() -> None:
    states = memory_states(("Q", "M"), memory=1)
    assert [state_key(s) for s in states] == ["", "MM", "MQ", "QM", "QQ"]
    assert memory_states(("Q", "M")) == memory_states(("M", "Q"))


def test_keys_round_trip() -> None:
    for state in memory_states(("M", "Q"), memory=3):
        assert parse_state_key(state_key(state)) == state
    assert state_key((Round("M", "Q"), Round("Q", "Q"))) == "MQ.QQ"


def test_bad_key_is_rejected() -> None:
    with pytest.raises(ValueError):
        parse_state_key("MQQ")


def test_every_state_renders_a_distinct_prompt() -> None:
    states = memory_states(("M", "Q"), memory=5)
    assert len({system_message(["M", "Q"], s) for s in states}) == len(states)


def test_option_orders_cover_both_positions() -> None:
    assert option_orders(["M", "Q"]) == [["M", "Q"], ["Q", "M"]]
    with pytest.raises(ValueError):
        option_orders(["M", "Q", "F"])


def test_letters_must_be_unique() -> None:
    with pytest.raises(ValueError):
        memory_states(("M", "M"))
