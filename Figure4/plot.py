"""Rebuild Figure 4 from the paired UAV mission records with NumPy and Matplotlib."""

import csv
import os
import tempfile
from collections import defaultdict
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "coastal-uav-mpl"))

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, LogNorm
from matplotlib import patheffects
from matplotlib.font_manager import findfont, FontProperties
from matplotlib.lines import Line2D
from matplotlib.patches import Polygon, Rectangle
import numpy as np


import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
OUT = HERE / "reproduced"
OUT.mkdir(exist_ok=True)
from simulation.current.results import PALETTE
from simulation.current.inputs import build_case, generate_workload, SEEDS

COLORS = PALETTE["method_colors"]
EDGES = np.linspace(0, 100, 41)
HEIGHT = 333
WIDTH = PALETTE["width_pt"]
TYPE_SIZE = 8.75
WCR_LIMIT = 82.5
COUNT_LIMIT = 110
WCR_TICKS = (0, 20, 40, 60, 80)
MEAN_DASH = (0, (2.65, 1.65))
PLOT_LEFT = 135.0
PLOT_RIGHT = 240.0
PLOT_WIDTH = PLOT_RIGHT - PLOT_LEFT
PLOT_HEIGHT = 22.5
MEAN_COLUMN = 247


def load_missions():
    observations = defaultdict(dict)
    with (HERE / "data/results.csv").open(newline="") as source:
        for row in csv.DictReader(source):
            name, seed = row["method"], int(row["seed"])
            completed = float(row["weighted_completed"])
            total = float(row["total_weight"])
            if not (
                completed.is_integer() and total.is_integer() and 0 <= completed <= total and total > 0
            ):
                raise ValueError(f"Invalid mission weights for {name}, seed {seed}")
            if seed in observations[name]:
                raise ValueError(f"Duplicate mission for {name}, seed {seed}")
            observations[name][seed] = (int(completed), int(total))

    assert set(observations) == set(COLORS)
    paired_seeds = set(observations["Proposed"])
    assert paired_seeds == set(SEEDS)
    assert all(set(group) == paired_seeds for group in observations.values())
    counts, means = {}, {}
    for name, group in observations.items():
        completed, total = np.asarray(list(group.values())).T
        # Exact integer binning, including WCR = 100% in the last bin.
        indices = np.minimum(39, (40 * completed) // total)
        counts[name] = np.bincount(indices, minlength=40)
        means[name] = np.mean(100 * completed / total)
        assert counts[name].sum() == 300
    return counts, means, paired_seeds


def wcr_histogram(ax, counts, mean, color, fill_alpha, line_width):
    assert EDGES[1:][counts > 0].max() <= WCR_LIMIT and max(counts) < COUNT_LIMIT
    ax.stairs(counts, EDGES, fill=True, facecolor=color, edgecolor="none", alpha=fill_alpha)
    marker = ax.axvline(
        mean,
        color=color,
        alpha=PALETTE["figure4_style"]["mean_marker_alpha"],
        linewidth=line_width,
        linestyle=MEAN_DASH,
        dash_capstyle="butt",
        zorder=3,
    )
    marker.set_path_effects(
        [patheffects.Stroke(linewidth=line_width + 0.65, foreground="white"), patheffects.Normal()]
    )
    ax.set(xlim=(0, WCR_LIMIT), ylim=(0, COUNT_LIMIT), yticks=[0, 100], xticks=WCR_TICKS)
    ax.tick_params(direction="out", length=2.7, width=0.96, pad=1.65)
    ax.spines[["top", "right"]].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set(linewidth=0.72, color="#7A7E7C")


def mean_heading(fig, y):
    fig.add_artist(
        Line2D(
            [195.5 / WIDTH, 202.2 / WIDTH],
            [y, y],
            transform=fig.transFigure,
            color=PALETTE["ink"],
            linewidth=1.05,
            linestyle=MEAN_DASH,
        )
    )
    fig.text(MEAN_COLUMN / WIDTH, y, "Mean WCR", ha="right", va="center")


def workflow_panel(fig, paired_seeds, proposed_counts, proposed_mean, fill_alpha):
    public = build_case("Figure4")
    tasks = range(1, 21)
    seeds = sorted(paired_seeds)
    values = np.array([generate_workload(public, seed)[1:] for seed in seeds])
    style = PALETTE["workload_style"]
    tones = LinearSegmentedColormap.from_list("workload", style["heatmap_ramp"])
    norm = LogNorm(10, 10000)
    assert values.min() >= norm.vmin and values.max() <= norm.vmax

    def text(x, top, string, **kwargs):
        return fig.text(x / WIDTH, 1 - top / HEIGHT, string, va="center", **kwargs)

    def axes(x, top, w, h):
        return fig.add_axes((x / WIDTH, 1 - (top + h) / HEIGHT, w / WIDTH, h / HEIGHT))

    text(2.6, 5.9, "a", fontweight="bold")
    text(23.5, 6.9, f"{len(seeds)} realizations × {len(tasks)} tasks")
    example_rows = (0, 1, 2, len(seeds) - 1)
    examples = values[list(example_rows)]
    assert np.min(examples) >= norm.vmin and np.max(examples) <= norm.vmax
    heat = axes(22.5, 15.6, 64, 29)
    heat.set(xlim=(0, 20), ylim=(0, 5))
    heat.set_frame_on(False)
    # The gap before row 300 marks the omitted realizations in the heatmap.
    centres = [4.5, 3.5, 2.5, 0.5]
    for cy, row in zip(centres, examples):
        for j, value in enumerate(row):
            heat.add_patch(
                Rectangle((j + 0.035, cy - 0.36), 0.93, 0.72, lw=0, facecolor=tones(norm(value)))
            )
        heat.add_patch(
            Rectangle(
                (-0.13, cy - 0.410), 20.26, 0.82, fill=False, edgecolor="#9AAEBB", lw=0.27, clip_on=False
            )
        )
    for j in (0, 4, 9, 14, 19):
        heat.plot(
            [j + 0.5] * 3,
            [1.27, 1.50, 1.73],
            ls="none",
            marker=".",
            markersize=1.3,
            markeredgewidth=0,
            color="#69869B",
        )
    heat.set_yticks(centres, labels=[str(i + 1) for i in example_rows])
    heat.set_xticks([0.5, 4.5, 9.5, 14.5, 19.5], labels=["1", "5", "10", "15", "20"])
    heat.tick_params(length=0, pad=1.5)
    heat.tick_params(axis="y", labelsize=6.65, pad=1.95)
    heat.set_xlabel("Task ID", labelpad=0.6)
    heat.set_ylabel("Realization", labelpad=0.9, fontsize=8.1)

    assert values.size == 6000
    key_ax = axes(88.5, 61.3, 16.5, 2.3)
    steps = np.linspace(0, 1, 65)
    key_ax.bar(
        steps[:-1],
        np.ones(64),
        width=np.diff(steps),
        align="edge",
        color=tones((steps[:-1] + steps[1:]) / 2),
        linewidth=0,
    )
    key_ax.set(xlim=(0, 1), ylim=(0, 1))
    key_ax.set_axis_off()
    text(101.2, 55.8, "Workload (Gcycles)", ha="center", fontsize=6.6)
    text(86.8, 62.5, "10", ha="right", fontsize=6.4)
    text(106.7, 62.5, "10,000", ha="left", fontsize=6.4)

    # Each row is evaluated by the same planner; the histogram uses its
    # actual mission records, exactly like the Proposed row in panel b.
    arrow = np.array(
        [
            (89.5, 27.8),
            (116.1, 27.8),
            (116.1, 25),
            (123.9, 32.4),
            (116.1, 39.8),
            (116.1, 37),
            (89.5, 37),
            (91.6, 32.4),
        ]
    )
    fig.add_artist(
        Polygon(
            np.column_stack((arrow[:, 0] / WIDTH, 1 - arrow[:, 1] / HEIGHT)),
            transform=fig.transFigure,
            closed=True,
            facecolor="#EEF3F6",
            edgecolor="#637A88",
            lw=0.64,
            joinstyle="round",
        )
    )
    text(105.2, 32.25, "method", ha="center", fontsize=7.85)
    hist = axes(PLOT_LEFT, 18, PLOT_WIDTH, PLOT_HEIGHT)
    proposed_color = tuple(COLORS["Proposed"]["sRGB"])
    wcr_histogram(hist, proposed_counts, proposed_mean, proposed_color, fill_alpha, 1.1)
    text(PLOT_LEFT - 6, 6.9, "Missions per bin")
    hist.set_xlabel("WCR (%)", labelpad=0.8)
    hist.text(
        0.035,
        0.93,
        f"{len(seeds)} runs,\none WCR each",
        ha="left",
        va="top",
        linespacing=0.95,
        transform=hist.transAxes,
    )
    mean_heading(fig, 1 - 6.9 / HEIGHT)
    fig.text(
        MEAN_COLUMN / WIDTH,
        1 - 18 / HEIGHT,
        f"{proposed_mean:.2f}%",
        va="top",
        ha="right",
        color=proposed_color,
    )


def draw(output_dir=OUT, fill_alpha=PALETTE["figure4_style"]["histogram_and_swatch_alpha"]):
    counts, means, paired_seeds = load_missions()
    ink = PALETTE["ink"]
    family = "Times New Roman"
    for weight in ("normal", "bold"):
        findfont(FontProperties(family=family, weight=weight), fallback_to_default=False)
    plt.rcParams.update(
        {
            "font.family": family,
            "font.size": TYPE_SIZE,
            "font.weight": "normal",
            "axes.labelsize": TYPE_SIZE,
            "xtick.labelsize": TYPE_SIZE,
            "ytick.labelsize": TYPE_SIZE,
            "legend.fontsize": TYPE_SIZE,
            "axes.labelweight": "normal",
            "text.color": ink,
            "axes.labelcolor": ink,
            "xtick.color": ink,
            "ytick.color": ink,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
            "svg.hashsalt": "uav-figure4-compact-vertical",
        }
    )
    fig = plt.figure(figsize=(WIDTH / 72, HEIGHT / 72), facecolor="white")
    workflow_panel(fig, paired_seeds, counts["Proposed"], means["Proposed"], fill_alpha)
    heading_y = 257.8 / HEIGHT
    fig.text(1.8 / WIDTH, heading_y, "b", va="center", fontweight="bold")
    fig.text(
        14 / WIDTH, heading_y, f"Each method used the same {len(paired_seeds)} realizations", va="center"
    )
    methods = sorted(means, key=means.get, reverse=True)
    stride = 25.25
    for i, name in enumerate(methods):
        bottom = i == len(methods) - 1
        y = 225.8 - i * stride
        ax = fig.add_axes([PLOT_LEFT / WIDTH, y / HEIGHT, PLOT_WIDTH / WIDTH, PLOT_HEIGHT / HEIGHT])
        swatch = COLORS[name]
        col = tuple(swatch["sRGB"])
        values = counts[name]
        line_width = 1.1 if i == 0 else 1.0
        wcr_histogram(ax, values, means[name], col, fill_alpha, line_width)
        ax.tick_params(axis="y", labelleft=(i == 0 or bottom))
        ax.tick_params(axis="x", bottom=bottom, labelbottom=bottom)
        label_y = y + PLOT_HEIGHT * 0.56
        fig.add_artist(
            Rectangle(
                (17.3 / WIDTH, (label_y - 2.7) / HEIGHT),
                14.5 / WIDTH,
                5.4 / HEIGHT,
                transform=fig.transFigure,
                facecolor=col,
                alpha=fill_alpha,
                lw=0,
            )
        )
        fig.text(
            35.0 / WIDTH,
            label_y / HEIGHT,
            name,
            va="center",
            fontsize=8.15,
            fontweight="bold" if name == "Proposed" else "normal",
        )
        rule_end = PLOT_LEFT - (13 if i == 0 or bottom else 3.6)
        fig.add_artist(
            Line2D(
                [17.3 / WIDTH, rule_end / WIDTH],
                [y / HEIGHT, y / HEIGHT],
                transform=fig.transFigure,
                linewidth=0.32,
                color="#D9DCD9",
                solid_capstyle="butt",
                zorder=0.5,
            )
        )
        fig.text(
            MEAN_COLUMN / WIDTH,
            (y + PLOT_HEIGHT) / HEIGHT,
            f"{means[name]:.2f}%",
            va="top",
            ha="right",
            color=col if i == 0 else ink,
        )
        if bottom:
            ax.tick_params(axis="x", labelsize=9.6, width=1.02, length=3.0)
            ax.set_xlabel("WCR (%)", labelpad=2.3)
    center_y = ((225.8 + PLOT_HEIGHT + y) / 2) / HEIGHT
    fig.text(6.2 / WIDTH, center_y, "Missions per bin", va="center", ha="center", rotation=90)
    for fmt in ("pdf", "svg", "png"):
        metadata = {"CreationDate": None, "ModDate": None} if fmt == "pdf" else {}
        if fmt == "svg":
            metadata["Date"] = None
        fig.savefig(output_dir / f"figure4.{fmt}", dpi=288, facecolor="white", metadata=metadata)
    plt.close(fig)


if __name__ == "__main__":
    draw()
