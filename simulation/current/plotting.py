"""Shared typography, geometry and symbols for the sensitivity analysis."""

import os, tempfile
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "coastal-f910-mpl"))
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import findfont, FontProperties
from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator
import numpy as np
from .results import PALETTE as PAL, PRO, DP, METHODS

W = PAL["width_pt"]
FONT = "Times New Roman"
SIZE, NOTE, XT = 8.75, 8.15, 9.60
INK, AXIS, GRID = PAL["ink"], "#7A7E7C", "#DFE4E5"
BLUE, NAVY = "#467D9F", PAL["workload_style"]["heatmap_ramp"][4]
COLORS = {k: tuple(v["sRGB"]) for k, v in PAL["method_colors"].items()}
ALPHA = PAL["figure4_style"]["histogram_and_swatch_alpha"]
RED = COLORS[PRO]
C = {k: (*v, ALPHA) for k, v in COLORS.items()}
SYM = {
    PRO: "o",
    "Weight Greedy": "^",
    "Mean-workload Greedy": "D",
    DP: "s",
    "Distribution-aware Myopic": "P",
    "Nearest Neighbor": "v",
    "Rollout": "h",
    "IO": ">",
    "ADAPT": "X",
}
ORDER = [
    PRO,
    "Weight Greedy",
    "Nearest Neighbor",
    "Mean-workload Greedy",
    DP,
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
        "font.size": SIZE,
        "axes.labelsize": SIZE,
        "xtick.labelsize": SIZE,
        "ytick.labelsize": SIZE,
        "legend.fontsize": SIZE,
        "text.color": INK,
        "axes.labelcolor": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
        "svg.hashsalt": "coastal-uav-dec",
        "savefig.facecolor": "white",
        "savefig.dpi": 360,
        "figure.dpi": 144,
        "pdf.compression": 8,
        "axes.unicode_minus": True,
    }
)


def canvas(h=264):
    f = plt.figure(figsize=(W / 72, h / 72), facecolor="white")
    f.h = h
    return f


def text(f, x, y, s, **kw):
    p = dict(ha="center", va="center", fontsize=SIZE)
    p.update(kw)
    return f.text(x / W, 1 - y / f.h, s, **p)


def line(f, x0, x1, y, color=GRID, lw=0.38):
    f.add_artist(
        Line2D(
            [x0 / W, x1 / W],
            [1 - y / f.h] * 2,
            transform=f.transFigure,
            color=color,
            lw=lw,
            solid_capstyle="butt",
        )
    )


def axes(f, left, top, width, height):
    ax = f.add_axes((left / W, 1 - (top + height) / f.h, width / W, height / f.h))
    ax.top = top
    ax.h = height
    ax.spines[["top", "right"]].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set(color=AXIS, linewidth=0.72)
    ax.tick_params(which="major", direction="out", width=0.96, length=2.7, pad=1.65, labelsize=SIZE)
    ax.minorticks_off()
    ax.set_axisbelow(True)
    return ax


def bottom(ax):
    ax.tick_params(axis="x", which="major", width=1.02, length=3.0, labelsize=XT)


def panel(
    f,
    letter,
    top,
    height,
    ylabel,
    ylim,
    yticks,
    x,
    ticks,
    xlabel="",
    labels=None,
    pad=0.30,
    log=False,
    ypos=-0.093,
):
    ax = axes(f, 30.5, top, 213, height)
    text(f, 2.6 if letter == "a" else 1.8, top + 2, letter, ha="left", weight="bold")
    if log:
        ax.set_yscale("log")
        ax.yaxis.set_minor_locator(NullLocator())
    ax.set_yticks(yticks)
    ax.set_ylim(*ylim)
    ax.set_ylabel(ylabel, fontsize=SIZE, labelpad=2.5)
    ax.yaxis.set_label_coords(ypos, 0.5)
    ax.grid(axis="y", color=GRID, lw=0.38)
    ax.set_xticks(ticks, labels=labels)
    ax.tick_params(axis="x", labelbottom=bool(xlabel))
    if xlabel:
        bottom(ax)
        ax.set_xlabel(xlabel, fontsize=SIZE, labelpad=2.3)
    pad = pad * (x[1] - x[0])
    ax.set_xlim(x[0] - pad, x[-1] + pad)
    return ax


def label(ax, x, y, s, dx=0, dy=0, color=INK, ha="center", size=NOTE, **kw):
    return ax.annotate(
        s,
        (x, y),
        xytext=(dx, dy),
        textcoords="offset points",
        ha=ha,
        va="center",
        color=color,
        fontsize=size,
        annotation_clip=False,
        zorder=39,
        **kw,
    )


def marker(m, legend=False):
    p = m == PRO
    s = SYM[m]
    cross = s in ("X", "P")
    ms = (4.65 if cross else 4.20) if legend else (3.76 if p else (3.90 if cross else 3.25))
    mew = (
        (0.95 if p else (0.78 if cross else 0.87))
        if legend
        else (1.0 if p else (0.66 if cross else 0.80))
    )
    return dict(ls="none", marker=s, mfc="white", mec=C[m], ms=ms, mew=mew)


def ring(ax, x, y):
    ax.plot(
        [x],
        [y],
        ls="none",
        marker="o",
        ms=7.2,
        mfc="none",
        mew=0.90,
        mec=RED,
        zorder=37,
        gid="default-ring",
    )


def curves(ax, x, d, default, marks=None, offset=(-6, 8)):
    i = np.flatnonzero(np.isclose(x, default)).item()
    p = (x[i], d[PRO][i])
    marks = marks or {}
    for j, (m, y) in enumerate(d.items()):
        ax.plot(
            x,
            y,
            color=C[m],
            lw=1.48 if m == PRO else 0.85,
            zorder=29.5 - j * 2,
            gid="curve-" + m.replace(" ", "_"),
        )
    for m, y in list(d.items())[::-1]:
        if m == PRO:
            ax.plot(*p, ls="none", marker="o", ms=9.6, mfc="white", mew=0, zorder=34)
        ax.plot(x, y, zorder=35 if m == PRO else 32, markevery=marks.get(m, 1), **marker(m))
    ring(ax, *p)
    label(ax, *p, f"{p[1]:.0f}%", *offset, color=RED, weight="bold", size=SIZE, gid="default-value")


def export(f, n, folder):
    f.canvas.draw()
    folder = Path(folder)
    folder.mkdir(exist_ok=True, parents=True)
    for fmt, metadata in [("pdf", {"CreationDate": None}), ("svg", {"Date": None}), ("png", {})]:
        f.savefig(folder / f"figure{n}.{fmt}", metadata=metadata)
    plt.close(f)


def inset_key(ax):
    """Use Figure 5's hollow markers. Shorten the top row to clear the descending curve in Fig. 10."""
    # Each entry gives the marker centre in points from the lower left of the panel.
    rows = [
        (21.55, [(5.9, PRO), (50.0, "Weight Greedy"), (110.8, "Rollout")]),
        (13.40, [(5.9, DP), (88.2, "Mean-workload Greedy"), (177.3, "IO")]),
        (5.25, [(5.9, "Nearest Neighbor"), (75.2, "Distribution-aware Myopic"), (177.3, "ADAPT")]),
    ]
    assert {m for _, row in rows for _, m in row} == set(METHODS)
    for height, row in rows:
        for start, method in row:
            key = method.replace(" ", "_")
            ax.plot(
                start / 213,
                height / ax.h,
                transform=ax.transAxes,
                gid="key-mark-" + key,
                zorder=38,
                **marker(method, True),
            )
            ax.text(
                (start + 5.05) / 213,
                (height - 2.53) / ax.h,
                "No uncertainty model" if method == DP else method,
                ha="left",
                va="baseline",
                transform=ax.transAxes,
                fontsize=NOTE,
                color=INK,
                weight="bold" if method == PRO else "normal",
                gid="key-name-" + key,
                zorder=38,
            )
