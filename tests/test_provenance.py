import json
from importlib import resources

import jsonschema
import pytest
from dulwich import porcelain

from abm_replay.provenance import (
    git_state,
    manifest,
    require_clean,
    template_hash,
    write_manifest,
)


@pytest.fixture
def repository(tmp_path):
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "a.py").write_bytes(b"x = 1\ny = 2\n")
    (tmp_path / "pyproject.toml").write_bytes(b"[project]\n")
    (tmp_path / "notes.md").write_bytes(b"text\n")
    porcelain.init(str(tmp_path))
    porcelain.add(str(tmp_path), [str(p) for p in tmp_path.rglob("*.*") if ".git" not in p.parts])
    porcelain.commit(str(tmp_path), b"first", author=b"t <t@t>", committer=b"t <t@t>")
    return tmp_path


def test_committed_tree_is_clean(repository) -> None:
    state = require_clean(False, repository)
    assert not state.dirty and len(state.commit) == 40


def test_line_endings_and_files_outside_the_code_do_not_count(repository) -> None:
    (repository / "src" / "a.py").write_bytes(b"x = 1\r\ny = 2\r\n")
    (repository / "notes.md").write_bytes(b"other\n")
    assert not git_state(repository).dirty


@pytest.mark.parametrize(
    ("change", "name"),
    [
        (lambda root: (root / "src" / "a.py").write_bytes(b"x = 3\n"), "src/a.py"),
        (lambda root: (root / "src" / "b.py").write_bytes(b""), "src/b.py"),
        (lambda root: (root / "src" / "a.py").unlink(), "src/a.py"),
        (lambda root: (root / "pyproject.toml").write_bytes(b"[x]\n"), "pyproject.toml"),
    ],
)
def test_dirty_tree_stops_the_run_unless_allowed(repository, change, name) -> None:
    change(repository)
    with pytest.raises(SystemExit, match=name):
        require_clean(False, repository)
    assert require_clean(True, repository).changed == (name,)


def test_directory_without_a_repository_counts_as_dirty(tmp_path) -> None:
    with pytest.raises(SystemExit, match="no git commit"):
        require_clean(False, tmp_path)


def test_manifest_matches_the_schema(repository, tmp_path) -> None:
    content = manifest(
        "game",
        git=git_state(repository),
        config={"memory": 2},
        seeds={"master": 0, "runs": 100},
        models=[{"checkpoint": "toy", "revision": "r1"}],
        templates={"ashery2025": template_hash(("M", "Q"))},
        tables={"toy": "0" * 64},
    )
    schema = resources.files("abm_replay").joinpath("manifest.schema.json").read_text("utf-8")
    jsonschema.validate(content, json.loads(schema))
    path = write_manifest(tmp_path / "manifests", content)
    assert path.name == f"{content['run_id']}.json"
    assert json.loads(path.read_text(encoding="utf-8")) == content


def test_template_hash_depends_on_the_names() -> None:
    assert template_hash(("M", "Q")) != template_hash(("F", "J"))
