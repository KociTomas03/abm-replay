"""Run manifests, and the refusal to run on uncommitted code.

Every run writes a manifest (schema: `manifest.schema.json`) with its configuration,
seeds, model revisions, template and table hashes, package versions, git commit and
hardware. It is a separate file from the results, which stay byte-identical on replay.

"Uncommitted" means that a file under `src/`, `pyproject.toml` or `uv.lock` differs
from the commit at HEAD, ignoring line endings. Git objects are read with dulwich, so
no git binary is needed in the container.
"""

import ctypes
import hashlib
import json
import os
import platform
import secrets
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path

from dulwich.errors import NotGitRepository
from dulwich.object_store import iter_tree_contents
from dulwich.repo import Repo

from abm_replay.ashery_prompt import (
    ANSWER_PREFIX,
    USER_MESSAGE,
    Round,
    system_message,
)

ROOT = Path(__file__).resolve().parents[2]
CODE_DIRECTORY = "src/"
CODE_FILES = ("pyproject.toml", "uv.lock")
CODE_SUFFIXES = (".py", ".toml", ".json")
PACKAGES = ("abm-replay", "numpy", "torch", "transformers", "huggingface-hub", "dulwich")


@dataclass(frozen=True)
class GitState:
    commit: str | None
    changed: tuple[str, ...]

    @property
    def dirty(self) -> bool:
        return self.commit is None or bool(self.changed)


def git_state(root: Path = ROOT) -> GitState:
    try:
        repo = Repo(str(root))
        head = repo.head()
    except (NotGitRepository, KeyError):
        return GitState(None, ())
    with repo:
        committed = {
            entry.path.decode(): entry.sha
            for entry in iter_tree_contents(repo.object_store, repo[head].tree)
        }
        code = {p for p in committed if p.startswith(CODE_DIRECTORY) or p in CODE_FILES}
        code |= {
            path.relative_to(root).as_posix()
            for path in (root / CODE_DIRECTORY).rglob("*")
            if path.suffix in CODE_SUFFIXES and "__pycache__" not in path.parts
        }
        changed = []
        for name in sorted(code):
            path = root / name
            if name not in committed or not path.is_file():
                changed.append(name)
                continue
            expected = repo[committed[name]].data.replace(b"\r\n", b"\n")
            if path.read_bytes().replace(b"\r\n", b"\n") != expected:
                changed.append(name)
    return GitState(head.decode(), tuple(changed))


def require_clean(allow_dirty: bool, root: Path = ROOT) -> GitState:
    """Stop the program on uncommitted code, unless that was asked for."""
    state = git_state(root)
    if state.dirty and not allow_dirty:
        reason = (
            "no git commit found"
            if state.commit is None
            else "changed: " + ", ".join(state.changed)
        )
        sys.exit(f"refusing to run on uncommitted code ({reason}); commit or pass --allow-dirty")
    return state


def template_hash(letters: Sequence[str]) -> str:
    """Hash of the rendered prompt for a fixed probe history with a match and a mismatch."""
    a, b = letters
    probe = system_message(letters, [Round(a, a), Round(a, b)])
    text = "\x00".join((probe, USER_MESSAGE, ANSWER_PREFIX))
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def memory_bytes() -> int:
    if os.name != "nt":
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")

    class Status(ctypes.Structure):
        _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [
            (name, ctypes.c_ulonglong)
            for name in ("total", "free", "page", "page_free", "virtual", "virtual_free", "extra")
        ]

    status = Status()
    status.length = ctypes.sizeof(Status)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status))
    return status.total


def package_versions() -> dict[str, str]:
    versions = {}
    for name in PACKAGES:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            continue
    return versions


def manifest(
    command: str,
    *,
    git: GitState,
    config: Mapping,
    seeds: Mapping | None = None,
    models: Sequence[Mapping[str, str]] = (),
    templates: Mapping[str, str] | None = None,
    tables: Mapping[str, str] | None = None,
) -> dict:
    now = datetime.now(UTC)
    return {
        "run_id": f"{now:%Y%m%dT%H%M%SZ}-{secrets.token_hex(3)}",
        "started_utc": now.isoformat(timespec="seconds"),
        "command": command,
        "argv": sys.argv[1:],
        "config": dict(config),
        "seeds": dict(seeds or {}),
        "models": [dict(m) for m in models],
        "template_hashes": dict(templates or {}),
        "table_hashes": dict(tables or {}),
        "packages": package_versions(),
        "python": platform.python_version(),
        "git": {"commit": git.commit, "dirty": git.dirty, "changed": list(git.changed)},
        "hardware": {
            "system": f"{platform.system()} {platform.release()}",
            "machine": platform.machine(),
            "processor": platform.processor() or platform.machine(),
            "cpus": os.cpu_count(),
            "memory_gb": round(memory_bytes() / 1024**3, 1),
        },
    }


def write_manifest(directory: Path, content: Mapping) -> Path:
    """`manifest.json` in a result directory; named by run id in a shared one."""
    directory.mkdir(parents=True, exist_ok=True)
    shared = directory.name == "manifests"
    path = directory / (f"{content['run_id']}.json" if shared else "manifest.json")
    path.write_text(json.dumps(content, indent=2) + "\n", encoding="utf-8", newline="\n")
    return path
