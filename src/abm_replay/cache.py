"""Persistent, content-addressed store of scored distributions.

A score is stored under a key that hashes everything that determines it: the model
identity (repo, revision, dtype), the scoring version, the prompt, the candidates and
the terminator. Thread count and batch size are deliberately not part of the key: they
move results by about 1e-5, so the first stored value is the one every replay uses,
and the settings it was computed with stay in its metadata.

Replay reads from the store only; nothing is ever recomputed for a stored key.

A store moves between machines as an export: one JSON line per score, sorted by key,
with a `.sha256` file beside it. Import checks the file against that checksum and every
row against its own key before writing anything. A key already present keeps its
stored value.

Usage:
  python -m abm_replay.cache export [--cache PATH] FILE
  python -m abm_replay.cache import [--cache PATH] FILE
"""

import argparse
import hashlib
import json
import sqlite3
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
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


_COLUMNS = (
    "key",
    "repo",
    "revision",
    "prompt_sha256",
    "prompt",
    "candidates",
    "terminator",
    "raw_logprobs",
    "terminated_logprobs",
    "prefix_free",
    "metadata",
    "created_at",
)
_INSERT = f"INSERT OR IGNORE INTO scores VALUES ({','.join('?' * len(_COLUMNS))})"


@dataclass(frozen=True)
class ImportReport:
    """`differing` counts rows whose key is already stored with other log-probabilities."""

    added: int
    present: int
    differing: int


def checksum_path(path: Path) -> Path:
    return path.with_name(path.name + ".sha256")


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
            self._db.executemany(_INSERT, rows)

    def export_to(self, path: Path | str) -> int:
        """Write every score to `path` and its checksum beside it; returns the count."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        rows = self._db.execute(f"SELECT {','.join(_COLUMNS)} FROM scores ORDER BY key")
        lines = [
            json.dumps(dict(zip(_COLUMNS, row, strict=True)), ensure_ascii=False) for row in rows
        ]
        data = "".join(line + "\n" for line in lines).encode("utf-8")
        path.write_bytes(data)
        digest = hashlib.sha256(data).hexdigest()
        checksum_path(path).write_bytes(f"{digest}  {path.name}\n".encode())
        return len(lines)

    def import_from(self, path: Path | str) -> ImportReport:
        """Add the scores of an export. All rows are verified before any is written."""
        path = Path(path)
        data = path.read_bytes()
        expected = checksum_path(path).read_text(encoding="utf-8").split()[0]
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError(f"{path} does not match {checksum_path(path).name}")
        rows = [json.loads(line) for line in data.decode("utf-8").split("\n") if line]
        for number, row in enumerate(rows, start=1):
            _verify_row(row, number)

        added = present = differing = 0
        with self._db:
            for row in rows:
                stored = self._db.execute(
                    "SELECT raw_logprobs, terminated_logprobs FROM scores WHERE key = ?",
                    (row["key"],),
                ).fetchone()
                if stored is None:
                    self._db.execute(_INSERT, [row[c] for c in _COLUMNS])
                    added += 1
                else:
                    present += 1
                    differing += stored != (row["raw_logprobs"], row["terminated_logprobs"])
        return ImportReport(added, present, differing)


def _verify_row(row: Mapping, number: int) -> None:
    """The key must follow from the row's content under the current scoring version."""
    request = ScoreRequest(row["prompt"], tuple(json.loads(row["candidates"])), row["terminator"])
    metadata = json.loads(row["metadata"])
    identity = {"repo": row["repo"], "revision": row["revision"], "dtype": metadata["dtype"]}
    if request_key(identity, request) != row["key"]:
        raise ValueError(
            f"row {number}: key does not match its content "
            f"(edited, or written under another scoring version than {SCORING_VERSION})"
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


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Export or import a score cache.")
    parser.add_argument("command", choices=["export", "import"])
    parser.add_argument("file", type=Path)
    parser.add_argument("--cache", type=Path, default=Path("runs/cache.sqlite"))
    args = parser.parse_args(argv)
    if args.command == "export" and not args.cache.exists():
        sys.exit(f"no cache at {args.cache}")
    with ScoreStore(args.cache) as store:
        if args.command == "export":
            print(f"exported {store.export_to(args.file)} scores to {args.file}")
        else:
            report = store.import_from(args.file)
            print(
                f"added {report.added}, already stored {report.present} "
                f"({report.differing} with different values, kept the stored ones)"
            )


if __name__ == "__main__":
    main()
