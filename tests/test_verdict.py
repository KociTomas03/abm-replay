import pytest
from test_game import follows_partner, write_table

from abm_replay.game import wilson
from abm_replay.verdict import main, verdict


def summary(converged: int) -> dict:
    return {"converged_fraction": converged / 100, "wilson_95": list(wilson(converged, 100))}


@pytest.mark.parametrize(
    ("table", "baseline", "expected"),
    [
        (100, 0, "PASS"),
        (90, 0, "PASS"),
        (89, 0, "PARTIAL"),
        (12, 0, "PARTIAL"),
        (0, 0, "FAIL"),
        (10, 0, "PARTIAL"),
        (5, 0, "FAIL"),
        (100, 100, "FAIL"),
        (20, 60, "FAIL"),
    ],
)
def test_rule(table: int, baseline: int, expected: str) -> None:
    assert verdict(summary(table), summary(baseline)) == expected


def test_report_has_one_verdict_per_table(tmp_path, capsys) -> None:
    write_table(tmp_path / "table.csv", p_m=follows_partner)
    main([str(tmp_path / "table.csv"), "--out", str(tmp_path / "out"), "--allow-dirty"])
    report = (tmp_path / "out" / "verdicts.md").read_text(encoding="utf-8")
    assert report == capsys.readouterr().out
    rows = [line.split("|")[1:-1] for line in report.splitlines()[2:]]
    assert [row[4].strip() for row in rows] == ["1", "0.5"]
    assert rows[0][-1].strip() in {"PASS", "PARTIAL", "FAIL"}
    assert rows[1][-1].strip() == "-"
