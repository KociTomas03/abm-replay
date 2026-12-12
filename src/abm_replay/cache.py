"""Persistent, content-addressed store of scored distributions.

A score is stored under a key that hashes everything that determines it: the model
identity (repo, revision, dtype), the scoring version, the prompt, the candidates and
the terminator. Thread count and batch size are deliberately not part of the key: they
move results by about 1e-5, so the first stored value is the one every replay uses,
and the settings it was computed with stay in its metadata.

Replay reads from the store only; nothing is ever recomputed for a stored key.
"""

import hashlib
import json
import sqlite3
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path

from abm_replay.llm.scorer import Scorer, make_distribution
from abm_replay.llm.types import ScoreRequest, ScoreResult

SCORING_VERSION = "1"
"""Bump when scoring changes meaning. 1: terminator matched by the first character of
the next token's text."""

IDENTITY_FIELDS = ("repo", "revision", "dtype")

_SCHEMA = """
CREATE TABLE IF NOT EXISTS scores (
    key TEXT PRIMARY KEY,
    repo TEXT NOT NULL,
    revision TEXT NOT NULL,
    prompt_sha256 TEXT NOT NULL,
    prompt TEXT NOT NULL,
    candidates TEXT NOT NULL,
    terminator TEXT,
    raw_logprobs TEXT NOT NULL,
    terminated_logprobs TEXT,
    prefix_free INTEGER NOT NULL,
    metadata TEXT NOT NULL,
    created_at TEXT NOT NULL
)
"""


def identity_from(metadata: Mapping[str, str]) -> dict[str, str]:
    missing = [f for f in IDENTITY_FIELDS if f not in metadata]
    if missing:
        raise ValueError(f"scorer metadata lacks {missing}")
    return {f: metadata[f] for f in IDENTITY_FIELDS}


def request_key(identity: Mapping[str, str], request: ScoreRequest) -> str:
    payload = {
        "identity": {f: identity[f] for f in IDENTITY_FIELDS},
        "scoring_version": SCORING_VERSION,
        "prompt": request.prompt,
        "candidates": list(request.candidates),
        "terminator": request.terminator,
    }
    text = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class ScoreStore:
    """SQLite file of scores. Writes commit per call, so an interrupted run keeps them."""

    def __init__(self, path: Path | str) -> None:
        if str(path) != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(str(path))
        self._db.execute(_SCHEMA)
        self._db.commit()

    def close(self) -> None:
        self._db.close()

    def __enter__(self) -> "ScoreStore":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def __len__(self) -> int:
        return self._db.execute("SELECT COUNT(*) FROM scores").fetchone()[0]

    def get_many(self, requests: Mapping[str, ScoreRequest]) -> dict[str, ScoreResult]:
        """Stored results for the given key -> request pairs; absent keys are left out."""
        found = {}
        keys = list(requests)
        for start in range(0, len(keys), 500):
            chunk = keys[start : start + 500]
            marks = ",".join("?" * len(chunk))
            rows = self._db.execute(
                "SELECT key, raw_logprobs, terminated_logprobs, prefix_free, metadata "
                f"FROM scores WHERE key IN ({marks})",
                chunk,
            )
            for key, raw, terminated, prefix_free, metadata in rows:
                request = requests[key]
                found[key] = ScoreResult(
                    request=request,
                    raw=make_distribution(request.candidates, json.loads(raw)),
                    terminated=(
                        make_distribution(request.candidates, json.loads(terminated))
                        if terminated is not None
                        else None
                    ),
                    prefix_free=bool(prefix_free),
                    metadata=json.loads(metadata),
                )
        return found

    def put_many(
        self, identity: Mapping[str, str], items: Sequence[tuple[str, ScoreResult]]
    ) -> None:
        now = datetime.now(UTC).isoformat()
        rows = [
            (
                key,
                identity["repo"],
                identity["revision"],
                hashlib.sha256(result.request.prompt.encode("utf-8")).hexdigest(),
                result.request.prompt,
                json.dumps(list(result.request.candidates), ensure_ascii=False),
                result.request.terminator,
                json.dumps(list(result.raw.logprobs)),
                (
                    json.dumps(list(result.terminated.logprobs))
                    if result.terminated is not None
                    else None
                ),
                int(result.prefix_free),
                json.dumps(dict(result.metadata), sort_keys=True),
                now,
            )
            for key, result in items
        ]
        with self._db:
            self._db.executemany(
                "INSERT OR IGNORE INTO scores VALUES (?,?,?,?,?,?,?,?,?,?,?,?)", rows
            )


class CachedScorer:
    """A `Scorer` that answers from a `ScoreStore` and scores only what is missing.

    Misses are scored in chunks and stored after each chunk, so a crash loses at most
    one chunk. `hits` and `misses` count requests answered from the store and scored.
    """

    def __init__(
        self,
        inner: Scorer,
        store: ScoreStore,
        identity: Mapping[str, str],
        chunk_size: int = 32,
    ) -> None:
        if chunk_size < 1:
            raise ValueError("chunk_size must be at least 1")
        self._inner = inner
        self._store = store
        self._identity = {f: identity[f] for f in IDENTITY_FIELDS}
        self._chunk_size = chunk_size
        self.hits = 0
        self.misses = 0

    def score(self, request: ScoreRequest) -> ScoreResult:
        return self.score_many([request])[0]

    def score_many(self, requests: Sequence[ScoreRequest]) -> list[ScoreResult]:
        keys = [request_key(self._identity, r) for r in requests]
        unique = dict(zip(keys, requests, strict=True))
        stored = self._store.get_many(unique)
        self.hits += sum(key in stored for key in keys)

        computed: dict[str, ScoreResult] = {}
        missing = [key for key in unique if key not in stored]
        for start in range(0, len(missing), self._chunk_size):
            chunk = missing[start : start + self._chunk_size]
            results = self._inner.score_many([unique[key] for key in chunk])
            pairs = list(zip(chunk, results, strict=True))
            self._store.put_many(self._identity, pairs)
            computed.update(pairs)
        self.misses += len(missing)

        out = []
        for key, request in zip(keys, requests, strict=True):
            if key in stored:
                result, source = stored[key], "hit"
            else:
                result, source = computed[key], "miss"
            out.append(
                ScoreResult(
                    request=request,
                    raw=result.raw,
                    terminated=result.terminated,
                    prefix_free=result.prefix_free,
                    metadata={**result.metadata, "cache": source},
                )
            )
        return out
