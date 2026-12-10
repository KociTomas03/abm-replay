import pytest

from abm_replay.checkpoints import DEFAULT_CHECKPOINTS, load_checkpoints


def test_bundled_registry_loads_and_has_defaults() -> None:
    registry = load_checkpoints()
    assert set(DEFAULT_CHECKPOINTS) <= set(registry)
    assert registry["base"].prompt_format == "completion"
    assert registry["instruct"].prompt_format == "chat"


def test_short_revision_is_rejected() -> None:
    text = """
[checkpoints.x]
repo = "org/model"
revision = "main"
stage = "base"
prompt_format = "completion"
"""
    with pytest.raises(ValueError, match="full commit hash"):
        load_checkpoints(text)


def test_unknown_prompt_format_is_rejected() -> None:
    text = f"""
[checkpoints.x]
repo = "org/model"
revision = "{"a" * 40}"
stage = "base"
prompt_format = "json"
"""
    with pytest.raises(ValueError, match="prompt_format"):
        load_checkpoints(text)
