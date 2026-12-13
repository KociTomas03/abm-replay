"""Apply the pre-registered convention criteria to exported policy tables.

Each table is simulated against its prior-only baseline (the same opening preference,
history ignored) with the same seeds. At temperature 1:

  PASS     a convention in at least 90 % of runs, with the 95 % Wilson interval
           above the baseline's
  FAIL     the interval overlaps the baseline's or lies below it
  PARTIAL  anything else

Temperature 0.5 is reported beside it and carries no verdict. All other settings are
the defaults of `abm_replay.game`: 24 agents, 100 runs, master seed 0; memory is 2
unless `--memory` says otherwise.

Usage: python -m abm_replay.verdict [--memory N] [--allow-dirty] --out DIR TABLE.csv ...
"""

import argparse
from collections.abc import Sequence
from pathlib import Path

from abm_replay.game import TablePolicy, models_of, simulate
from abm_replay.provenance import manifest, require_clean, write_manifest

PASS_FRACTION = 0.9
VERDICT_TEMPERATURE = 1.0
REPORTED_TEMPERATURES = (VERDICT_TEMPERATURE, 0.5)
MEMORY = 2

HEADER = (
    "checkpoint",
    "payoffs",
    "names",
    "memory",
    "T",
    "converged",
    "95% CI",
    "baseline",
    "median",
    "share of first name",
    "match rate (baseline)",
    "verdict",
)


def verdict(table: dict, baseline: dict) -> str:
    """The rule on two summaries from `game.simulate`."""
    if table["wilson_95"][0] <= baseline["wilson_95"][1]:
        return "FAIL"
    return "PASS" if table["converged_fraction"] >= PASS_FRACTION else "PARTIAL"


def evaluate(table: TablePolicy, out: Path, memory: int = MEMORY) -> list[tuple[str, ...]]:
    """One report row per temperature; the simulation outputs go under `out`."""
    names = "".join(table.letters)
    rows = []
    for temperature in REPORTED_TEMPERATURES:
        summaries = {}
        for policy in ("table", "prior"):
            run = f"{table.checkpoint}-{table.payoffs}-{names}-m{memory}"
            directory = out / f"{run}-T{temperature:g}-{policy}"
            summaries[policy] = simulate(
                directory, policy, table, memory=memory, temperature=temperature
            )
        result, baseline = summaries["table"], summaries["prior"]
        low, high = result["wilson_95"]
        median = result["median_interactions"]
        share = result[f"share_{table.letters[0]}"]
        rows.append(
            (
                table.checkpoint,
                table.payoffs,
                names,
                str(memory),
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
    parser.add_argument("--memory", type=int, default=MEMORY)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--allow-dirty", action="store_true", help="run on uncommitted code")
    args = parser.parse_args(argv)
    git = require_clean(args.allow_dirty)

    tables = [TablePolicy.load(path, args.memory) for path in args.tables]
    report = markdown([row for t in tables for row in evaluate(t, args.out, args.memory)])
    (args.out / "verdicts.md").write_text(report, encoding="utf-8", newline="\n")
    write_manifest(
        args.out,
        manifest(
            "verdict",
            config={"memory": args.memory, "temperatures": list(REPORTED_TEMPERATURES)},
            seeds={"master": 0, "runs": 100},
            models=models_of(tables),
            tables={str(path.name): t.sha256 for path, t in zip(args.tables, tables, strict=True)},
            git=git,
        ),
    )
    print(report, end="")


if __name__ == "__main__":
    main()
