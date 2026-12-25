"""Rebuild Table IV (sync latency) and the per-case Lockstep vs. FR distribution from the recorded results."""

import argparse
import csv
from pathlib import Path
from statistics import median

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from benchmarks import paper_style as ps
from benchmarks import paper_tables


def render(results: Path, output: Path):
    output.mkdir(parents=True, exist_ok=True)
    with (results / "vs_fr_distribution.csv").open() as source:
        distribution = list(csv.DictReader(source))
    with (results / "vs_fr_summary.csv").open() as source:
        summary = list(csv.DictReader(source))
    ps.apply()
    fig, ax = plt.subplots(figsize=(ps.COL_W, 1.8))
    for row in summary:
        i = int(row["order"])
        values = [
            float(r["delta_percent"])
            for r in distribution
            if r["cell"] == row["cell"]
            for _ in range(int(r["count"]))
        ]
        if len(values) != int(row["n"]) or median(values) != float(row["median_percent"]):
            raise ValueError("Figure summary and frequency table disagree")
        color = "#d62728" if i < 8 else "#555555"
        ax.bar(i, median(values), width=0.62, color=color, alpha=0.35, linewidth=0)
        ax.scatter([i] * len(values), values, s=5, color=color, zorder=3, linewidths=0)
        ax.text(i, 2.5, "%+.0f" % median(values), ha="center", va="bottom", fontsize=6)
    ax.axhline(0, color="black", linewidth=0.5)
    ax.set_xticks([int(r["order"]) for r in summary])
    ax.set_xticklabels([r["cell"].replace(" ", "\n") for r in summary], fontsize=6)
    ax.set_ylabel("Ours vs. FR (%)")
    ax.set_ylim(-70, 10)
    ax.set_title("Lockstep vs. FR per case, environments A and B", fontsize=8, fontweight="bold")
    ps.bar_axes(ax)
    fig.tight_layout()
    fig.savefig(output / "vs_fr_per_case.pdf", metadata={"Creator": "Lockstep"})
    fig.savefig(output / "vs_fr_per_case.png", dpi=300)
    plt.close(fig)
    paper_tables.render(results, output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--output", type=Path, default=Path("outputs/paper"))
    args = parser.parse_args()
    render(args.results, args.output)
