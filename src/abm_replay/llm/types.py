from collections.abc import Mapping
from dataclasses import dataclass, field


@dataclass(frozen=True)
class ScoreRequest:
    """A prompt and the candidate continuations to score.

    With a `terminator`, terminated scoring also requires that the text after the
    candidate starts with that character, so that "Momo" and "Momoko" become disjoint
    events. Without it only raw scores exist.
    """

    prompt: str
    candidates: tuple[str, ...]
    terminator: str | None = None

    def __post_init__(self) -> None:
        if not self.candidates:
            raise ValueError("at least one candidate is required")
        if len(set(self.candidates)) != len(self.candidates):
            raise ValueError(f"candidates must be unique: {self.candidates}")
        if self.terminator == "":
            raise ValueError("terminator must be None or non-empty")


@dataclass(frozen=True)
class Distribution:
    """Log-probabilities of the candidates and what they imply.

    `lost_mass` is 1 minus the total probability of the candidates. It is only a
    proper "probability outside the valid actions" when the candidates are
    disjoint events; a negative value means they overlap.
    """

    candidates: tuple[str, ...]
    logprobs: tuple[float, ...]
    lost_mass: float
    probabilities: tuple[float, ...]


@dataclass(frozen=True)
class ScoreResult:
    request: ScoreRequest
    raw: Distribution
    terminated: Distribution | None
    prefix_free: bool
    metadata: Mapping[str, str] = field(default_factory=dict)
