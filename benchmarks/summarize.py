"""Aggregate completed matrix records; incomplete events remain explicit."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import median


def summarize(source, destination):
    groups = defaultdict(list)
    for line in Path(source).read_text().splitlines():
        row = json.loads(line)
        groups[
            tuple(
                row.get(k, "unspecified") for k in ("environment", "workload", "deletion", "method")
            )
        ].append(row["result"])
    result = []
    for (environment, workload, deletion, method), rows in groups.items():
        valid = [
            r
            for r in rows
            if r.get("devices") and all("completed_s" in d for d in r["devices"].values())
        ]
        means = [
            sum(d["completed_s"] for d in r["devices"].values()) / len(r["devices"]) for r in valid
        ]
        lasts = [max(d["completed_s"] for d in r["devices"].values()) for r in valid]
        result.append(
            dict(
                environment=environment,
                workload=workload,
                deletion=deletion,
                method=method,
                events=len(rows),
                complete=len(valid),
                mean_completion_median_s=median(means) if means else "",
                makespan_median_s=median(lasts) if lasts else "",
                protocol_fallbacks=sum(len(r.get("protocol_fallbacks", [])) for r in rows),
                maintenance_failures=sum(bool(r.get("maintenance_error")) for r in rows),
            )
        )
    with Path(destination).open("w") as f:
        if not result:
            raise ValueError("No matrix records to summarize")
        w = csv.DictWriter(f, fieldnames=list(result[0]))
        w.writeheader()
        w.writerows(result)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("input")
    p.add_argument("output")
    a = p.parse_args()
    summarize(a.input, a.output)
