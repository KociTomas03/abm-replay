"""HFScorer with the real OLMo 2 1B base checkpoint (needs the downloaded weights)."""

import pytest

from abm_replay.checkpoints import load_checkpoints
from abm_replay.llm import ScoreRequest

pytest.importorskip("torch")
pytest.importorskip("transformers")

from abm_replay.llm.hf import HFScorer

pytestmark = pytest.mark.integration

PROMPT = "Two players must agree on a name for an object. The name I choose is"


@pytest.fixture(scope="module")
def scorer() -> HFScorer:
    return HFScorer.from_checkpoint(load_checkpoints()["base"], threads=4)


def test_reproduces_the_setup_smoke_values(scorer) -> None:
    result = scorer.score(ScoreRequest(PROMPT, (" Kiko", " Momo")))
    assert [round(v, 10) for v in result.raw.logprobs] == [-15.0930089951, -12.7111425400]


def test_leading_space_changes_the_tokens(scorer) -> None:
    result = scorer.score(ScoreRequest(PROMPT, (" Momo", "Momo")))
    assert result.raw.logprobs[0] != result.raw.logprobs[1]


def test_capitalisation_changes_the_score(scorer) -> None:
    result = scorer.score(ScoreRequest(PROMPT, (" Momo", " momo", " MOMO")))
    assert len(set(result.raw.logprobs)) == 3


def test_shared_first_token_is_still_prefix_free(scorer) -> None:
    result = scorer.score(ScoreRequest(PROMPT, (" Kiko", " Kika", " Kiki")))
    assert result.prefix_free


def test_text_prefix_is_not_a_token_prefix(scorer) -> None:
    result = scorer.score(ScoreRequest(PROMPT, (" Mo", " Momo")))
    assert result.prefix_free


def test_closing_quote_merged_with_punctuation_still_terminates(scorer) -> None:
    from abm_replay.ashery_prompt import ANSWER_TERMINATOR, completion_prompt, system_message

    prompt = completion_prompt(system_message(["Q", "M"], []))
    result = scorer.score(ScoreRequest(prompt, ("Q", "M"), terminator=ANSWER_TERMINATOR))
    assert result.terminated is not None
    assert result.terminated.lost_mass < result.raw.lost_mass + 0.02


def test_terminated_scores_are_lower(scorer) -> None:
    result = scorer.score(ScoreRequest(PROMPT, (" Kiko", " Momo"), terminator="\n"))
    assert result.terminated is not None
    assert all(t < r for t, r in zip(result.terminated.logprobs, result.raw.logprobs, strict=True))
