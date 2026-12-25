import csv
from pathlib import Path

import pytest

from benchmarks.paper_tables import cells_from_cases, check_latency, latency_markdown, read_csv

RESULTS = Path(__file__).resolve().parents[1] / "results"


def test_recorded_cells_match_per_case_records():
    # Environments C and D: nine methods in C and four measured methods in D, two workloads each.
    assert check_latency(RESULTS) == 26


def test_cells_use_cases_with_fr_only():
    rows = [
        {
            "environment": "X",
            "workload": "doc",
            "case": c,
            "method": m,
            "mean_completion_s": v,
            "makespan_s": v,
        }
        for c, m, v in [
            ("c1", "FR", "10"),
            ("c1", "Lockstep", "4"),
            ("c2", "FR", "20"),
            ("c2", "Lockstep", "5"),
            ("c3", "Lockstep", "100"),
        ]
    ]
    cases, mean, last, delta = cells_from_cases(rows)[("X", "doc", "Lockstep")]
    assert cases == 2 and mean == pytest.approx(4.5) and last == pytest.approx(4.5)
    assert delta == pytest.approx(-67.5)


def test_tampered_row_is_rejected(tmp_path):
    for name in ("sync_latency.csv", "sync_latency_cases.csv"):
        (tmp_path / name).write_bytes((RESULTS / name).read_bytes())
    rows = read_csv(tmp_path / "sync_latency.csv")
    for row in rows:
        if (row["environment"], row["workload"], row["method"]) == ("C", "doc", "Lockstep"):
            row["mean_completion_s"] = str(float(row["mean_completion_s"]) + 0.01)
    with (tmp_path / "sync_latency.csv").open("w", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    with pytest.raises(ValueError):
        check_latency(tmp_path)


def test_markdown_lists_every_cell():
    rows = read_csv(RESULTS / "sync_latency.csv")
    text = latency_markdown(rows)
    for cell in {"/".join((r["environment"], r["workload"], r["deletion"])) for r in rows}:
        assert "| " + cell + " |" in text
