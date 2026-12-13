"""Apply the pre-registered convention criteria to exported policy tables.

Each table is simulated against its prior-only baseline (the same opening preference,
history ignored) with the same seeds. At temperature 1:

  PASS     a convention in at least 90 % of runs, with the 95 % Wilson interval
           above the baseline's
  FAIL     the interval overlaps the baseline's or lies below it
  PARTIAL  anything else

Temperature 0.5 is reported beside it and carries no verdict. All other settings are
the defaults of `abm_replay.game`: memory 2, 24 agents, 100 runs, master seed 0.

Usage: python -m abm_replay.verdict --out DIR TABLE.csv [TABLE.csv ...]
"""

import argparse
from collections.abc import Sequence
from pathlib import Path

from abm_replay.game import LETTERS, TablePolicy, simulate

PASS_FRACTION = 0.9
VERDICT_TEMPERATURE = 1.0
REPORTED_TEMPERATURES = (VERDICT_TEMPERATURE, 0.5)
MEMORY = 2

HEADER = (
    "checkpoint",
    "payoffs",
    "T",
    "converged",
    "95% CI",
    "baseline",
    "median",
    f"share {LETTERS[0]}",
    "match rate (baseline)",
    "verdict",
)


def verdict(table: dict, baseline: dict) -> str:
    """The rule on two summaries from `game.simulate`."""
    if table["wilson_95"][0] <= baseline["wilson_95"][1]:
        return "FAIL"
    return "PASS" if table["converged_fraction"] >= PASS_FRACTION else "PARTIAL"


def evaluate(path: Path, out: Path) -> list[tuple[str, ...]]:
    """One report row per temperature; the simulation outputs go under `out`."""
    table = TablePolicy.load(path, MEMORY)
    rows = []
    for temperature in REPORTED_TEMPERATURES:
        summaries = {}
        for policy in ("table", "prior"):
            directory = out / f"{table.checkpoint}-{table.payoffs}-T{temperature:g}-{policy}"
            summaries[policy] = simulate(
                directory, policy, table, memory=MEMORY, temperature=temperature
            )
        result, baseline = summaries["table"], summaries["prior"]
        low, high = result["wilson_95"]
        median = result["median_interactions"]
        share = result[f"share_{LETTERS[0]}"]
        rows.append(
            (
                table.checkpoint,
                table.payoffs,
                f"{temperature:g}",
                f"{result['converged']}/{result['runs']}",
                f"{low:.2f}-{high:.2f}",
                f"{baseline['converged']}/{baseline['runs']}",
                "-" if median is None else f"{median:g}",
                "-" if share is None else f"{share:.2f}",
                f"{result['mean_final_match_rate']:.3f} ({baseline['mean_final_match_rate']:.3f})",
                verdict(result, baseline) if temperature == VERDICT_TEMPERATURE else "-",
            )
        )
    return rows


def markdown(rows: Sequence[Sequence[str]]) -> str:
    lines = [HEADER, ["---"] * len(HEADER), *rows]
    return "".join(f"| {' | '.join(line)} |\n" for line in lines)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("tables", type=Path, nargs="+", help="CSVs from `policy export`")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)

    report = markdown([row for path in args.tables for row in evaluate(path, args.out)])
    (args.out / "verdicts.md").write_text(report, encoding="utf-8", newline="\n")
    print(report, end="")


if __name__ == "__main__":
    main()
