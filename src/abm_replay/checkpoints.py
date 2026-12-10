"""Registry of pinned model checkpoints."""

import tomllib
from dataclasses import dataclass
from importlib.resources import files
from typing import Literal

DEFAULT_CHECKPOINTS = ("base", "sft", "instruct")


@dataclass(frozen=True)
class Checkpoint:
    name: str
    repo: str
    revision: str
    stage: str
    prompt_format: Literal["completion", "chat"]


def load_checkpoints(text: str | None = None) -> dict[str, Checkpoint]:
    if text is None:
        text = files("abm_replay").joinpath("checkpoints.toml").read_text(encoding="utf-8")
    table = tomllib.loads(text)["checkpoints"]
    registry = {name: Checkpoint(name=name, **fields) for name, fields in table.items()}
    for checkpoint in registry.values():
        _validate(checkpoint)
    return registry


def _validate(checkpoint: Checkpoint) -> None:
    revision = checkpoint.revision
    if len(revision) != 40 or any(c not in "0123456789abcdef" for c in revision):
        raise ValueError(f"{checkpoint.name}: revision must be a full commit hash: {revision!r}")
    if checkpoint.prompt_format not in ("completion", "chat"):
        raise ValueError(f"{checkpoint.name}: unknown prompt_format {checkpoint.prompt_format!r}")
