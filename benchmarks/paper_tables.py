"""Rebuild Table IV of the paper (sync latency) from the recorded results.

Environments A and B are stored as cell aggregates in ``results/sync_latency.csv``.
Environments C and D also have per-case records in ``results/sync_latency_cases.csv``,
and their cells are recomputed from those records and compared with the stored rows.
"""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import median

METHODS = ("FR", "ER", "LR", "CB", "ST", "HF", "Lockstep-Fixed-A3", "Lockstep-serial", "Lockstep")


def read_csv(path: Path) -> list[dict]:
    with path.open(newline="") as source:
        return list(csv.DictReader(source))


def cells_from_cases(rows: list[dict]) -> dict:
    """Return {(environment, workload, method): (cases, mean_s, makespan_s, delta_percent)}.

    A cell uses the cases in which FR was also measured, so that every column of a row
    covers the same cases. ``mean_s`` and ``makespan_s`` are medians over those cases of
    the per-event mean completion time over devices and of the last commit. The change
    against FR is the median over cases of the relative difference in the same case.
    """
    by_row = defaultdict(dict)
    for r in rows:
        by_row[(r["environment"], r["workload"])].setdefault(r["case"], {})[r["method"]] = r
    cells = {}
    for (environment, workload), cases in by_row.items():
        paired = [v for v in cases.values() if "FR" in v]
        for method in METHODS:
            got = [v for v in paired if method in v]
            if not got:
                continue
            mean = [float(v[method]["mean_completion_s"]) for v in got]
            last = [float(v[method]["makespan_s"]) for v in got]
            delta = [
                100.0
                * (
                    float(v[method]["mean_completion_s"]) / float(v["FR"]["mean_completion_s"])
                    - 1.0
                )
                for v in got
            ]
            cells[(environment, workload, method)] = (
                len(got),
                median(mean),
                median(last),
                median(delta),
            )
    return cells


def _close(a: float, b: float) -> bool:
    return abs(a - b) <= 1e-9 * max(1.0, abs(a), abs(b))


def check_latency(results: Path) -> int:
    """Compare the cells recomputed from per-case records with the stored rows; return the count."""
    stored = {
        (r["environment"], r["workload"], r["method"]): r
        for r in read_csv(results / "sync_latency.csv")
        if r["deletion"] == "update"
    }
    cells = cells_from_cases(read_csv(results / "sync_latency_cases.csv"))
    for key, (cases, mean, last, delta) in cells.items():
        row = stored.get(key)
        if row is None or row["status"] != "measured":
            raise ValueError(f"no measured row for {key}")
        if int(row["cases"]) != cases:
            raise ValueError(f"{key}: {row['cases']} cases stored, {cases} recomputed")
        if not (
            _close(float(row["mean_completion_s"]), mean) and _close(float(row["makespan_s"]), last)
        ):
            raise ValueError(f"{key}: stored medians differ from the per-case records")
        if key[2] == "Lockstep" and not _close(float(row["paired_FR_delta_percent"]), delta):
            raise ValueError(f"{key}: stored change against FR differs from the per-case records")
    for key, row in stored.items():
        if key[0] in {k[0] for k in cells} and row["status"] == "measured" and key not in cells:
            raise ValueError(f"{key}: measured row without per-case records")
    return len(cells)


def latency_markdown(rows: list[dict]) -> str:
    methods = [m for m in METHODS if any(r["method"] == m for r in rows)]
    cells = list(dict.fromkeys((r["environment"], r["workload"], r["deletion"]) for r in rows))
    lines = [
        "| Cell | " + " | ".join(methods) + " | Lockstep vs. FR |",
        "|---|" + "---:|" * (len(methods) + 1),
    ]
    for cell in cells:
        out = []
        change = ""
        for method in methods:
            (row,) = [
                r
                for r in rows
                if (r["environment"], r["workload"], r["deletion"]) == cell
                and r["method"] == method
            ]
            if row["status"] == "measured":
                out.append(
                    "%.2f (%.2f)" % (float(row["mean_completion_s"]), float(row["makespan_s"]))
                )
            else:
                out.append(row["status"])
            if method == "Lockstep" and row["paired_FR_delta_percent"]:
                change = "%+.1f%%" % float(row["paired_FR_delta_percent"])
        lines.append("| " + "/".join(cell) + " | " + " | ".join(out) + " | " + change + " |")
    lines.extend(
        [
            "",
            "Seconds: median per-event mean completion over devices (median makespan).",
            "Lockstep vs. FR: median paired change per case.",
            "Cohorts and case counts are in sync_latency.csv. Some columns come from separate runs.",
            "",
        ]
    )
    return "\n".join(lines)


def render(results: Path, output: Path) -> int:
    checked = check_latency(results)
    output.mkdir(parents=True, exist_ok=True)
    (output / "sync_latency.md").write_text(
        latency_markdown(read_csv(results / "sync_latency.csv"))
    )
    return checked


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--output", type=Path, default=Path("outputs/paper"))
    args = parser.parse_args()
    n = render(args.results, args.output)
    print(f"{n} cells of environments C and D match their per-case records")
    print(f"wrote {args.output / 'sync_latency.md'}")
