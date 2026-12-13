"""Figure 6. Draw the budget sweep from the local mission records."""

import os
import tempfile
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "coastal-budget-mpl"))
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties, findfont
from matplotlib.lines import Line2D
from matplotlib.ticker import StrMethodFormatter
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
OUT = HERE / "reproduced"
OUT.mkdir(exist_ok=True)
from simulation.current.results import PALETTE, METHODS, budgets

W, H = PALETTE["width_pt"], 284
TYPE_SIZE, METHOD_SIZE, X_TICK_SIZE = 8.75, 8.15, 9.60
FONT = "Times New Roman"
INK, AXIS, GRID = PALETTE["ink"], "#7A7E7C", "#DFE4E5"
COLORS = {k: tuple(v["sRGB"]) for k, v in PALETTE["method_colors"].items()}
ALPHA = PALETTE["figure4_style"]["histogram_and_swatch_alpha"]
RED = COLORS["Proposed"]
BLUE = PALETTE["workload_style"]["heatmap_ramp"][4]
RING_DIAMETER, RING_WIDTH, CLEARANCE = 7.2, 0.90, 0.75
SYMBOLS = {
    "Proposed": "o",
    "Weight Greedy": "^",
    "Mean-workload Greedy": "D",
    "Mean-workload DP": "s",
    "Distribution-aware Myopic": "P",
    "Nearest Neighbor": "v",
    "Rollout": "h",
    "IO": ">",
    "ADAPT": "X",
}
# Stagger overlapping symbols. Each line still uses all thirteen budgets.
MARK_AT = {
    "IO": [1, 5, 9],
    "Mean-workload Greedy": [2, 6, 10],
    "Rollout": [0, 4, 8, 12],
    "Weight Greedy": [3, 7, 11],
    "Mean-workload DP": [0, 5, 8],
    "ADAPT": [1, 4, 9, 12],
    "Distribution-aware Myopic": [2, 7, 11],
}
MEAN_OFFSET_PT = (-6.0, 8.0)
RESOURCE_LEGEND_OFFSET_PT = (25.0, -10.4)
RESOURCE_LABEL_SIZE = 8.15
ORDER = [
    "Proposed",
    "Weight Greedy",
    "Nearest Neighbor",
    "Mean-workload Greedy",
    "Mean-workload DP",
    "Distribution-aware Myopic",
    "Rollout",
    "IO",
    "ADAPT",
]
for weight in ("normal", "bold"):
    findfont(FontProperties(family=FONT, weight=weight), fallback_to_default=False)
mpl.rcParams.update(
    {
        "font.family": FONT,
        "font.size": TYPE_SIZE,
        "axes.labelsize": TYPE_SIZE,
        "xtick.labelsize": TYPE_SIZE,
        "ytick.labelsize": TYPE_SIZE,
        "legend.fontsize": TYPE_SIZE,
        "text.color": INK,
        "axes.labelcolor": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
        "svg.hashsalt": "coastal-budget",
        "savefig.facecolor": "white",
        "savefig.dpi": 360,
        "figure.dpi": 144,
        "pdf.compression": 8,
    }
)


def panel(fig, x, letter, top, height, ylabel, ylim, yticks, xlabel):
    ax = fig.add_axes([30.5 / W, 1 - (top + height) / H, 213 / W, height / H])
    fig.text(
        (2.6 if letter == "a" else 1.8) / W,
        1 - (top + 2) / H,
        letter,
        va="center",
        fontsize=TYPE_SIZE,
        weight="bold",
    )
    ax.spines[["top", "right"]].set_visible(False)
    for side in ["left", "bottom"]:
        ax.spines[side].set_color(AXIS)
        ax.spines[side].set_linewidth(0.72)
    ax.tick_params(which="major", direction="out", width=0.96, length=2.7, pad=1.65, labelsize=TYPE_SIZE)
    ax.tick_params(
        axis="x", which="major", width=1.02, length=3.0, labelsize=X_TICK_SIZE, labelbottom=True
    )
    ax.set_xlabel(xlabel, fontsize=TYPE_SIZE, labelpad=2.3)
    ax.minorticks_off()
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=GRID, lw=0.38)
    ax.set_yticks(yticks)
    ax.set_ylim(*ylim)
    ax.set_ylabel(ylabel, fontsize=TYPE_SIZE, labelpad=2.5)
    ax.yaxis.set_label_coords(-0.093, 0.5)
    ax.set_xticks(x[::2])
    ax.xaxis.set_major_formatter(StrMethodFormatter("{x:.0f}"))
    pad = 0.30 * (x[1] - x[0])
    ax.set_xlim(x[0] - pad, x[-1] + pad)
    return ax


def sweep(fig, x, d, xlabel):
    ax = panel(fig, x, "a", 5, 142, "Mean WCR (%)", (0, 68), [0, 20, 40, 60], xlabel)
    idx = d["idx"]
    center = ([x[idx]], [d["mean"][idx, 0]])
    handles = {}
    for j, name in enumerate(METHODS):
        color, marker, z = (*COLORS[name], ALPHA), SYMBOLS[name], 30 - j * 2
        proposed = name == "Proposed"
        value = d["mean"][:, j]
        ax.plot(x, value, color=color, lw=1.48 if proposed else 0.85, ls="-", zorder=z - 0.5)
        if proposed:
            diameter = RING_DIAMETER + RING_WIDTH + 2 * CLEARANCE
            ax.plot(*center, ls="none", marker="o", ms=diameter, mfc="white", mew=0, zorder=z - 0.4)
        size = 3.76 if proposed else (3.90 if marker in ("X", "P") else 3.25)
        edge = 1.0 if proposed else (0.66 if marker in ("X", "P") else 0.80)
        ax.plot(
            x,
            value,
            ls="none",
            marker=marker,
            ms=size,
            mfc="white",
            mec=color,
            mew=edge,
            zorder=32,
            markevery=MARK_AT.get(name, 1),
        )
        handles[name] = Line2D(
            [],
            [],
            ls="none",
            marker=marker,
            mfc="white",
            mec=color,
            ms=4.65 if marker in ("P", "X") else 4.20,
            mew=0.95 if proposed else (0.78 if marker in ("P", "X") else 0.87),
        )
    ax.plot(
        *center, ls="none", marker="o", ms=RING_DIAMETER, mfc="none", mew=RING_WIDTH, mec=RED, zorder=33
    )
    # Keep the ring on the raw mean and place the rounded label above its left edge.
    xy = (x[idx], d["mean"][idx, 0])
    ax.annotate(
        f"{xy[1]:.0f}%",
        xy,
        xytext=MEAN_OFFSET_PT,
        textcoords="offset points",
        color=RED,
        ha="center",
        va="center",
        weight="bold",
        fontsize=TYPE_SIZE,
        annotation_clip=False,
        zorder=39,
    )
    legend = ax.legend(
        [handles[k] for k in ORDER],
        ORDER,
        loc="lower right",
        bbox_to_anchor=(1.001, 0.007),
        ncol=3,
        frameon=False,
        edgecolor="none",
        framealpha=1,
        fancybox=False,
        facecolor="white",
        borderaxespad=0,
        borderpad=0.02,
        prop={"size": METHOD_SIZE, "family": FONT},
        labelcolor=INK,
        labelspacing=0.10,
        columnspacing=0.60,
        handlelength=0.77,
        handletextpad=0.29,
        markerscale=1.0,
    )
    legend.get_texts()[0].set_weight("bold")
    legend.set_zorder(38)
    from matplotlib.offsetbox import VPacker

    columns = [p for p in legend.findobj(VPacker) if len(p.get_children()) == 3]
    columns[0].align = "right"
    return ax


def resources(fig, x, d, xlabel):
    ax = panel(fig, x, "b", 181, 75, "Budget used (%)", (28, 105), [40, 60, 80, 100], xlabel)
    keys = []
    for y, c, marker, ls, label in zip(
        d["util"], ["#467D9F", BLUE], ["o", "s"], ["-", (0, (4, 2))], ["Time", "Energy"]
    ):
        symbol = dict(
            marker=marker, mfc="white" if marker == "s" else c, ms=3.05, mec=c, mew=0.85, color=c
        )
        ax.plot(x, y, lw=1.15, ls=ls, **symbol)
        keys.append(Line2D([], [], ls="none", label=label, **symbol))
        # Use the gap below the 40% gridline for the low starting value.
        # The two labels at the right share an alignment in both figures.
        for i in (0, -1):
            dx, dy, align = (-1.6, -7.8, "left") if i == 0 else (1.6, -7.8, "right")
            if i == 0 and y[i] < 40:
                dx, dy = 11.2, (32.45 - y[i]) * 75 / (105 - 28)
            ax.annotate(
                f"{y[i]:.1f}%",
                (x[i], y[i]),
                xytext=(dx, dy),
                textcoords="offset points",
                ha=align,
                va="center",
                fontsize=RESOURCE_LABEL_SIZE,
                color=c,
                zorder=6,
                gid=f"endpoint-{label.lower()}-{int(x[i])}",
            )
    # Move both resource keys together, keeping the symbols aligned with the text.
    dx, dy = RESOURCE_LEGEND_OFFSET_PT
    key_transform = mpl.transforms.offset_copy(ax.transAxes, fig=fig, x=dx, y=dy, units="points")
    key_y = (50 - 28) / (105 - 28)
    # Keep the horizontal gridline clear of the resource labels and their symbols.
    ax.legend(
        handles=keys,
        ncol=2,
        loc="center left",
        bbox_to_anchor=(0.45, key_y),
        bbox_transform=key_transform,
        frameon=True,
        framealpha=1,
        facecolor="white",
        edgecolor="none",
        fancybox=False,
        borderpad=0.25,
        columnspacing=1.05,
        handletextpad=0.51,
        handlelength=0.66,
        markerscale=1.43,
        fontsize=TYPE_SIZE,
    )
    return ax


def draw(n, x, d, xlabel):
    fig = plt.figure(figsize=(W / 72, H / 72), facecolor="white")
    a = sweep(fig, x, d, xlabel)
    b = resources(fig, x, d, xlabel)
    assert not a.get_shared_x_axes().joined(a, b) and not a.get_shared_y_axes().joined(a, b)
    assert a.get_xlim() == b.get_xlim() and a.get_xlabel() == b.get_xlabel() == xlabel
    fig.canvas.draw()
    for fmt, metadata in [("pdf", {"CreationDate": None}), ("svg", {"Date": None}), ("png", {})]:
        fig.savefig(OUT / f"figure{n}.{fmt}", metadata=metadata)
    plt.close(fig)


if __name__ == "__main__":
    x, data = budgets(HERE, 6)
    draw(6, x, data, "Energy budget (kJ)")
