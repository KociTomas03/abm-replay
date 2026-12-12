import hashlib
from dataclasses import replace

import pytest

from abm_replay import cache
from abm_replay.cache import (
    CachedScorer,
    ImportReport,
    ScoreStore,
    checksum_path,
    identity_from,
    request_key,
)
from abm_replay.llm import ScoreRequest
from abm_replay.llm.fake import FakeScorer
from abm_replay.policy import cases

IDENTITY = {"repo": "org/model", "revision": "abc123", "dtype": "float32"}
PROMPTS = [f"prompt {i}" for i in range(10)]
RAW = {p: {"M": -0.1 - i / 7, "Q": -2.3 + i / 11} for i, p in enumerate(PROMPTS)}
TERMINATED = {p: {"M": -0.4 - i / 13, "Q": -2.9 + i / 17} for i, p in enumerate(PROMPTS)}


def requests(prompts=PROMPTS) -> list[ScoreRequest]:
    return [ScoreRequest(p, ("M", "Q"), "'") for p in prompts]


def fake() -> FakeScorer:
    return FakeScorer(RAW, TERMINATED)


@pytest.fixture
def store():
    with ScoreStore(":memory:") as s:
        yield s


def test_second_pass_never_calls_the_model(store) -> None:
    first_inner = fake()
    first = CachedScorer(first_inner, store, IDENTITY).score_many(requests())
    second_inner = fake()
    second_scorer = CachedScorer(second_inner, store, IDENTITY)
    second = second_scorer.score_many(requests())
    assert first_inner.calls == 10
    assert second_inner.calls == 0
    assert (second_scorer.hits, second_scorer.misses) == (10, 0)
    for a, b in zip(first, second, strict=True):
        assert a.raw == b.raw
        assert a.terminated == b.terminated
        assert (a.metadata["cache"], b.metadata["cache"]) == ("miss", "hit")


def test_stored_floats_round_trip_exactly(store) -> None:
    direct = fake().score_many(requests())
    CachedScorer(fake(), store, IDENTITY).score_many(requests())
    replayed = CachedScorer(fake(), store, IDENTITY).score_many(requests())
    for d, r in zip(direct, replayed, strict=True):
        assert d.raw.logprobs == r.raw.logprobs
        assert d.terminated.probabilities == r.terminated.probabilities
        assert d.terminated.lost_mass == r.terminated.lost_mass


def test_mixed_hits_and_misses_keep_request_order(store) -> None:
    CachedScorer(fake(), store, IDENTITY).score_many(requests(PROMPTS[::2]))
    inner = fake()
    results = CachedScorer(inner, store, IDENTITY).score_many(requests())
    assert inner.calls == 5
    assert [r.request.prompt for r in results] == PROMPTS
    assert [r.metadata["cache"] for r in results] == ["hit", "miss"] * 5


def test_duplicate_requests_are_scored_once(store) -> None:
    inner = fake()
    results = CachedScorer(inner, store, IDENTITY).score_many(requests(["prompt 1"] * 3))
    assert inner.calls == 1
    assert len(results) == 3


@pytest.mark.parametrize(
    "change",
    [
        lambda i, r: ({**i, "revision": "other"}, r),
        lambda i, r: ({**i, "repo": "org/other"}, r),
        lambda i, r: ({**i, "dtype": "bfloat16"}, r),
        lambda i, r: (i, ScoreRequest(r.prompt + " ", r.candidates, r.terminator)),
        lambda i, r: (i, ScoreRequest(r.prompt, ("Q", "M"), r.terminator)),
        lambda i, r: (i, ScoreRequest(r.prompt, r.candidates, None)),
    ],
)
def test_key_depends_on_everything_that_determines_a_score(change) -> None:
    request = requests()[0]
    assert request_key(*change(IDENTITY, request)) != request_key(IDENTITY, request)


def test_key_depends_on_scoring_version(monkeypatch) -> None:
    request = requests()[0]
    before = request_key(IDENTITY, request)
    monkeypatch.setattr(cache, "SCORING_VERSION", "2")
    assert request_key(IDENTITY, request) != before


def test_key_ignores_threads_and_batch_size() -> None:
    request = requests()[0]
    noisy = {**IDENTITY, "threads": "8", "batch_size": "16"}
    assert request_key(noisy, request) == request_key(IDENTITY, request)


class FailsOnCall:
    def __init__(self, inner: FakeScorer, failing_call: int) -> None:
        self.inner, self.failing_call, self.count = inner, failing_call, 0

    def score(self, request):
        return self.score_many([request])[0]

    def score_many(self, batch):
        self.count += 1
        if self.count == self.failing_call:
            raise RuntimeError("killed")
        return self.inner.score_many(batch)


def test_interrupted_run_keeps_finished_chunks(store) -> None:
    with pytest.raises(RuntimeError):
        CachedScorer(FailsOnCall(fake(), 3), store, IDENTITY, chunk_size=3).score_many(requests())
    assert len(store) == 6
    inner = fake()
    resumed = CachedScorer(inner, store, IDENTITY, chunk_size=3)
    resumed.score_many(requests())
    assert inner.calls == 4
    assert (resumed.hits, resumed.misses) == (6, 4)


def test_store_persists_in_a_file(tmp_path) -> None:
    path = tmp_path / "sub" / "cache.sqlite"
    with ScoreStore(path) as store:
        CachedScorer(fake(), store, IDENTITY).score_many(requests())
    inner = fake()
    with ScoreStore(path) as store:
        CachedScorer(inner, store, IDENTITY).score_many(requests())
    assert inner.calls == 0


def test_identity_requires_repo_revision_and_dtype() -> None:
    assert identity_from({**IDENTITY, "threads": "8"}) == IDENTITY
    with pytest.raises(ValueError):
        identity_from({"repo": "org/model"})


def test_policy_cases_cover_every_state_in_both_orders() -> None:
    all_cases = cases()
    assert len(all_cases) == 2730
    assert all_cases[0].state == "" and all_cases[0].options == ("M", "Q")
    assert all_cases[1].state == "" and all_cases[1].options == ("Q", "M")
    assert len({(c.state, c.options) for c in all_cases}) == 2730


class WithDtype(FakeScorer):
    """FakeScorer whose metadata carries the dtype, as HFScorer's does."""

    def score(self, request):
        result = super().score(request)
        return replace(result, metadata={**result.metadata, "dtype": "float32"})


def filled(path) -> ScoreStore:
    store = ScoreStore(path)
    CachedScorer(WithDtype(RAW, TERMINATED), store, IDENTITY).score_many(requests())
    return store


def test_exported_cache_hits_from_another_folder(tmp_path) -> None:
    with filled(tmp_path / "a" / "cache.sqlite") as source:
        assert source.export_to(tmp_path / "a" / "scores.jsonl") == 10
    moved = tmp_path / "b"
    moved.mkdir()
    for name in ("scores.jsonl", "scores.jsonl.sha256"):
        (tmp_path / "a" / name).rename(moved / name)
    inner = fake()
    with ScoreStore(moved / "cache.sqlite") as target:
        assert target.import_from(moved / "scores.jsonl") == ImportReport(10, 0, 0)
        replayed = CachedScorer(inner, target, IDENTITY).score_many(requests())
    assert inner.calls == 0
    assert [r.raw.logprobs for r in replayed] == [
        r.raw.logprobs for r in fake().score_many(requests())
    ]


def test_export_is_deterministic(tmp_path) -> None:
    with filled(":memory:") as store:
        store.export_to(tmp_path / "one.jsonl")
        store.export_to(tmp_path / "two.jsonl")
    assert (tmp_path / "one.jsonl").read_bytes() == (tmp_path / "two.jsonl").read_bytes()


def test_changed_file_fails_the_checksum(tmp_path) -> None:
    path = tmp_path / "scores.jsonl"
    with filled(":memory:") as store:
        store.export_to(path)
    path.write_bytes(path.read_bytes().replace(b"prompt 1", b"prompt X", 1))
    with ScoreStore(":memory:") as target:
        with pytest.raises(ValueError, match="does not match"):
            target.import_from(path)
        assert len(target) == 0


def test_row_that_does_not_match_its_key_is_rejected_entirely(tmp_path) -> None:
    path = tmp_path / "scores.jsonl"
    with filled(":memory:") as store:
        store.export_to(path)
    lines = path.read_bytes().split(b"\n")
    lines[-2] = lines[-2].replace(b'"revision": "abc123"', b'"revision": "other"')
    data = b"\n".join(lines)
    path.write_bytes(data)
    checksum_path(path).write_text(f"{hashlib.sha256(data).hexdigest()}  {path.name}\n")
    with ScoreStore(":memory:") as target:
        with pytest.raises(ValueError, match="row 10"):
            target.import_from(path)
        assert len(target) == 0


def test_import_keeps_stored_values_and_reports_differences(tmp_path) -> None:
    path = tmp_path / "scores.jsonl"
    with filled(":memory:") as store:
        store.export_to(path)
    other = {p: {"M": -1.0, "Q": -1.0} for p in PROMPTS[:3]}
    with ScoreStore(":memory:") as target:
        CachedScorer(WithDtype(other, other), target, IDENTITY).score_many(requests(PROMPTS[:3]))
        assert target.import_from(path) == ImportReport(7, 3, 3)
        kept = CachedScorer(fake(), target, IDENTITY).score(requests()[0])
    assert kept.raw.logprobs == (-1.0, -1.0)
