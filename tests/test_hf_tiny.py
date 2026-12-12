"""HFScorer on a tiny randomly initialised OLMo 2 with a character tokenizer: no download."""

import math

import pytest

from abm_replay.llm import ScoreRequest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from abm_replay.llm.hf import HFScorer  # noqa: E402

pytestmark = pytest.mark.llm

ALPHABET = "abcdefghij \n"
VOCAB = list(ALPHABET)


def encode(text: str) -> list[int]:
    return [ALPHABET.index(ch) for ch in text]


@pytest.fixture(scope="module")
def model():
    torch.manual_seed(0)
    config = transformers.Olmo2Config(
        vocab_size=len(ALPHABET),
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        max_position_embeddings=64,
        pad_token_id=None,
    )
    return transformers.Olmo2ForCausalLM(config).eval()


@pytest.fixture(scope="module")
def scorer(model) -> HFScorer:
    return HFScorer(model, encode, {"checkpoint": "tiny"}, VOCAB)


def next_token_logprob(model, ids: list[int], token: int) -> float:
    """Independent reference: run the model on exactly `ids` and read the next token."""
    with torch.inference_mode():
        logits = model(torch.tensor([ids])).logits[0, -1]
    return torch.log_softmax(logits, dim=-1)[token].item()


def test_single_token_matches_reference(model, scorer) -> None:
    result = scorer.score(ScoreRequest("abc", ("d", "e")))
    for candidate, value in zip(result.raw.candidates, result.raw.logprobs, strict=True):
        expected = next_token_logprob(model, encode("abc"), encode(candidate)[0])
        assert value == pytest.approx(expected, abs=1e-5)


def test_multi_token_is_sum_of_conditionals(model, scorer) -> None:
    value = scorer.score(ScoreRequest("ab", ("cde",))).raw.logprobs[0]
    ids = encode("ab")
    expected = 0.0
    for token in encode("cde"):
        expected += next_token_logprob(model, ids, token)
        ids = [*ids, token]
    assert value == pytest.approx(expected, abs=1e-5)


def test_terminated_adds_the_terminator(model, scorer) -> None:
    result = scorer.score(ScoreRequest("ab", ("cd", "e"), terminator="\n"))
    assert result.terminated is not None
    for i, candidate in enumerate(("cd", "e")):
        ids = encode("ab" + candidate)
        newline = next_token_logprob(model, ids, encode("\n")[0])
        expected = result.raw.logprobs[i] + newline
        assert result.terminated.logprobs[i] == pytest.approx(expected, abs=1e-5)
        assert result.terminated.logprobs[i] < result.raw.logprobs[i]


def test_terminator_counts_every_token_starting_with_it(model) -> None:
    vocab = [*VOCAB]
    vocab[ALPHABET.index("j")] = "\nj"
    scorer = HFScorer(model, encode, {}, vocab)
    result = scorer.score(ScoreRequest("ab", ("c",), terminator="\n"))
    ids = encode("abc")
    p_newline = math.exp(next_token_logprob(model, ids, ALPHABET.index("\n")))
    p_merged = math.exp(next_token_logprob(model, ids, ALPHABET.index("j")))
    expected = result.raw.logprobs[0] + math.log(p_newline + p_merged)
    assert result.terminated is not None
    assert result.terminated.logprobs[0] == pytest.approx(expected, abs=1e-5)


def test_multi_character_terminator_is_rejected(scorer) -> None:
    with pytest.raises(ValueError, match="single character"):
        scorer.score(ScoreRequest("ab", ("c",), terminator="\n\n"))


def test_whole_vocabulary_leaves_nothing_lost(scorer) -> None:
    result = scorer.score(ScoreRequest("abc", tuple(ALPHABET)))
    assert result.raw.lost_mass == pytest.approx(0.0, abs=1e-5)
    assert result.prefix_free


def test_overlapping_candidates_are_flagged(scorer) -> None:
    result = scorer.score(ScoreRequest("abc", ("d", "de")))
    assert not result.prefix_free


def test_same_request_gives_identical_scores(scorer) -> None:
    request = ScoreRequest("abc", ("de", "f"), terminator="\n")
    first, second = scorer.score(request), scorer.score(request)
    assert first.raw.logprobs == second.raw.logprobs
    assert first.terminated == second.terminated


BATCH = [
    ScoreRequest("abc", ("d", "efg"), terminator="\n"),
    ScoreRequest("a", ("bcdefghij", "j")),
    ScoreRequest("ghij", ("a", "b", "cc"), terminator=" "),
]


def all_logprobs(results) -> list[float]:
    values = []
    for r in results:
        values += r.raw.logprobs
        values += r.terminated.logprobs if r.terminated else ()
    return values


def test_batched_matches_unbatched(model) -> None:
    unbatched = [HFScorer(model, encode, {}, VOCAB).score(r) for r in BATCH]
    batched = HFScorer(model, encode, {}, VOCAB, batch_size=16).score_many(BATCH)
    assert all_logprobs(batched) == pytest.approx(all_logprobs(unbatched), abs=1e-5)


@pytest.mark.parametrize("batch_size", [1, 2, 3, 7])
def test_batch_size_only_changes_rounding(model, batch_size: int) -> None:
    reference = HFScorer(model, encode, {}, VOCAB, batch_size=16).score_many(BATCH)
    chunked = HFScorer(model, encode, {}, VOCAB, batch_size=batch_size).score_many(BATCH)
    assert all_logprobs(chunked) == pytest.approx(all_logprobs(reference), abs=1e-5)


def test_padding_does_not_leak(model) -> None:
    short = ScoreRequest("ab", ("c",))
    long = ScoreRequest("abcdefghij", ("abcdefghij",))
    alone = HFScorer(model, encode, {}, VOCAB).score(short).raw.logprobs
    padded = (
        HFScorer(model, encode, {}, VOCAB, batch_size=2).score_many([short, long])[0].raw.logprobs
    )
    assert padded == pytest.approx(alone, abs=1e-5)


def test_batch_size_is_recorded(model) -> None:
    scorer = HFScorer(model, encode, {}, VOCAB, batch_size=4)
    assert scorer.score(BATCH[0]).metadata["batch_size"] == "1"
    assert scorer.score_many(BATCH)[0].metadata["batch_size"] == "4"


def test_zero_batch_size_is_rejected(model) -> None:
    with pytest.raises(ValueError, match="batch_size"):
        HFScorer(model, encode, {}, VOCAB, batch_size=0)


def test_empty_prompt_is_rejected(scorer) -> None:
    with pytest.raises(ValueError, match="prompt"):
        scorer.score(ScoreRequest("", ("a",)))


def test_metadata_is_attached(scorer) -> None:
    result = scorer.score(ScoreRequest("a", ("b",)))
    assert result.metadata["scorer"] == "hf"
    assert result.metadata["checkpoint"] == "tiny"
    assert math.isfinite(result.raw.logprobs[0])


def test_cached_scorer_returns_the_direct_result(scorer) -> None:
    from abm_replay.cache import CachedScorer, ScoreStore

    identity = {"repo": "tiny", "revision": "0", "dtype": "float32"}
    request = [ScoreRequest("abc", ("d", "ef"), "j"), ScoreRequest("ba", ("c", "de"), "j")]
    direct = scorer.score_many(request)
    with ScoreStore(":memory:") as store:
        CachedScorer(scorer, store, identity).score_many(request)
        replayed = CachedScorer(scorer, store, identity).score_many(request)
    for d, r in zip(direct, replayed, strict=True):
        assert r.metadata["cache"] == "hit"
        assert d.raw == r.raw
        assert d.terminated == r.terminated
