"""Publication style for aggregate figures."""

import matplotlib as mpl

COL_W = 3.5  # single column, inches
PAGE_W = 7.16  # double column, inches

# (color, hatch) per bar series. Baselines first, ours last.
BAR_STYLES = [
    ("#8c564b", "\\\\"),  # brown, back-diagonal
    ("#1f77b4", "|||"),  # blue, vertical
    ("#ff7f0e", "---"),  # orange, horizontal
    ("#2ca02c", "//"),  # green, diagonal
    ("#d62728", "xx"),  # red, cross
    ("#9467bd", "-"),  # purple, sparse horizontal (ours)
]
OURS = BAR_STYLES[-1]

# (color, linestyle, marker) per line series. Ours first, as in Galaxy Fig. 8.
LINE_STYLES = [
    ("#2ca02c", "-", "o"),
    ("#1f77b4", "--", "*"),
    ("#ff7f0e", "-.", "^"),
    ("#d62728", ":", "s"),
    ("#9467bd", "--", "D"),
    ("#7f7f7f", "--", "v"),
]


def apply(font_size=8):
    """Set global rcParams. Call once before creating figures."""
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": font_size,
            "axes.titlesize": font_size,
            "axes.labelsize": font_size,
            "xtick.labelsize": font_size - 1,
            "ytick.labelsize": font_size - 1,
            "legend.fontsize": font_size - 1,
            "axes.linewidth": 0.8,
            "axes.edgecolor": "black",
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.color": "#b0b0b0",
            "grid.linestyle": "--",
            "grid.linewidth": 0.6,
            "hatch.linewidth": 0.8,
            "legend.frameon": True,
            "legend.fancybox": False,
            "legend.edgecolor": "black",
            "legend.framealpha": 1.0,
            "legend.borderaxespad": 0.3,
            "lines.linewidth": 1.8,
            "lines.markersize": 4,
            "pdf.fonttype": 42,  # embed TrueType fonts
            "ps.fonttype": 42,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.02,
            "savefig.dpi": 300,
        }
    )


def bar_kw(i):
    """Keyword arguments for ax.bar() for the i-th method (white hatch on color)."""
    color, hatch = BAR_STYLES[i % len(BAR_STYLES)]
    return dict(color=color, hatch=hatch, edgecolor="white", linewidth=0)


def line_kw(i):
    """Keyword arguments for ax.plot() for the i-th method."""
    color, ls, marker = LINE_STYLES[i % len(LINE_STYLES)]
    return dict(color=color, linestyle=ls, marker=marker)


def bar_axes(ax):
    """Bar charts in both papers show horizontal grid lines only."""
    ax.grid(axis="x", visible=False)
    ax.grid(axis="y", visible=True)


def top_legend(fig, handles, labels, y=1.0, ncol=None):
    """One framed legend row above all subplots."""
    leg = fig.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5, y),
        ncol=ncol or len(labels),
        columnspacing=1.2,
        handlelength=2.0,
    )
    leg.get_frame().set_linewidth(mpl.rcParams["axes.linewidth"])
    return leg


def mark_oom(ax, x, text="X"):
    """Red marker where a method runs out of memory; caption: "X indicates OOM"."""
    ax.text(
        x, 0, text, color="red", ha="center", va="bottom", fontsize=mpl.rcParams["font.size"] + 1
    )
