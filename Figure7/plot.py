"""Figure 7. Compute paired ablation effects and draw the manuscript figure."""

from pathlib import Path
from collections import defaultdict
import csv, math, os, tempfile

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "uav-figure7-mpl"))
import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties, findfont
from matplotlib.lines import Line2D

import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
OUT = HERE / "reproduced"
OUT.mkdir(exist_ok=True)
from simulation.current.results import PALETTE as STYLE
from simulation.current.inputs import SEEDS

DATA = HERE / "data"
W = STYLE["width_pt"]
FONT = "Times New Roman"
for weight in ("normal", "bold"):
    findfont(FontProperties(family=FONT, weight=weight), fallback_to_default=False)
INK, AXIS = STYLE["ink"], "#7A7E7C"
TXT, SMALL, TICK = 8.75, 8.15, 9.60
mpl.rcParams.update(
    {
        "font.family": FONT,
        "font.size": TXT,
        "text.color": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "axes.labelcolor": INK,
        "axes.labelsize": TXT,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
        "svg.hashsalt": "uav-f7-ablation",
        "savefig.facecolor": "white",
        "savefig.dpi": 360,
        "figure.dpi": 144,
        "pdf.compression": 8,
        "axes.unicode_minus": True,
    }
)
BUDGETS = (("Default", 1800, 360), ("Less time", 1200, 360), ("Less energy", 1800, 240))
FULL, FUTURE, UNC, PRIORITY, SKIP = (
    "Proposed",
    "Myopic Top",
    "Mean-workload DP",
    "No priority factor",
    "No proactive skip",
)
ROWS = (FUTURE, UNC, PRIORITY, SKIP)
NAME = {
    FULL: "Proposed",
    FUTURE: "No future value",
    UNC: "No uncertainty model",
    PRIORITY: "No priority factor",
    SKIP: "No proactive skip",
}
ALPHA = STYLE["figure4_style"]["histogram_and_swatch_alpha"]
RED = tuple(STYLE["method_colors"][FULL]["sRGB"])
GOLD = tuple(STYLE["method_colors"][UNC]["sRGB"])
# Hue identifies a variant across budgets. Only the gold fill inherits Figure 5's opacity.
FILL = {method: tuple(rgb) for method, rgb in STYLE["ablation_colors"].items()}
FILL[UNC] = (*GOLD, ALPHA)


def read(filename):
    with open(DATA / filename, "rt", encoding="utf-8-sig", newline="") as stream:
        yield from csv.DictReader(stream)


def compute():
    """Losing, tied and winning missions all contribute to the denominator."""
    missions = defaultdict(dict)
    for row in read("results.csv"):
        key = (int(float(row["point"])), row["method"])
        seed, value = int(row["seed"]), float(row["weighted_completed"])
        assert seed not in missions[key] and float(row["total_weight"]) == 140 and 0 <= value <= 140
        missions[key][seed] = value
    ref = missions[0, FULL]
    assert set(ref) == set(SEEDS)
    assert set(missions) == {(i, m) for i in range(3) for m in (*ROWS, FULL)}
    d = {}
    for key, values in missions.items():
        i, method = key
        assert values.keys() == ref.keys() and len(values) == 300
        n = len(values)
        delta = [missions[i, FULL][s] - values[s] for s in sorted(ref)]
        mean = math.fsum(values.values()) * 100 / (140 * n)
        loss = math.fsum(delta) * 100 / (140 * n)
        lower = sum(x > 0 for x in delta)
        equal = sum(x == 0 for x in delta)
        higher = sum(x < 0 for x in delta)
        assert lower + equal + higher == n
        d[key] = dict(
            wcr=mean,
            loss=loss,
            n=n,
            lower=lower,
            equal=equal,
            higher=higher,
            lower_pct=lower * 100 / n,
            equal_pct=equal * 100 / n,
            higher_pct=higher * 100 / n,
        )
    return d


def canvas(height):
    f = plt.figure(figsize=(W / 72, height / 72), facecolor="white")
    f.h = height
    return f


def text(f, x, y, s, **kwargs):
    attrs = dict(ha="center", va="center", fontsize=TXT)
    attrs.update(kwargs)
    return f.text(x / W, 1 - y / f.h, s, **attrs)


def marker(f, x, y, default):
    def dot(sz, stroke, color, tag):
        f.add_artist(
            Line2D(
                [x / W],
                [1 - y / f.h],
                transform=f.transFigure,
                ls="none",
                marker="o",
                ms=sz,
                mew=stroke,
                mfc="white",
                mec=color,
                gid=tag,
                zorder=8,
            )
        )

    if default:
        dot(7.2, 0.9, RED, "default-ring")
    dot(3.76, 1.0, (*RED, ALPHA), None)


def axes(f, left, top, length, height):
    ax = f.add_axes((left / W, 1 - (top + height) / f.h, length / W, height / f.h))
    ax.spines[["top", "right"]].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set(color=AXIS, linewidth=0.72)
    ax.tick_params(axis="x", direction="out", width=1.02, length=3.0, labelsize=TICK, pad=1.65)
    ax.tick_params(axis="y", direction="out", width=0.96, length=2.7, labelsize=TXT, pad=1.65)
    ax.minorticks_off()
    return ax


# Allow room for the 8.75 pt row labels while keeping each 0–10 axis 44 pt wide.
LEFT, STEP, LEN = 84.75, 56.75, 44.0
OUTCOMES = ("lower", "equal", "higher")


def head(f, d, base):
    text(f, LEFT - 4.5, base + 13.6, "Proposed WCR", ha="right", fontsize=TXT)
    for i, (title, _, _) in enumerate(BUDGETS):
        xc = LEFT + STEP * i + LEN / 2
        text(f, xc - 25.7, base, "abc"[i], weight="bold")
        text(f, xc + 2.9, base, title)
        marker(f, xc - 16.4, base + 13, i == 0)
        text(f, xc + 3.9, base + 13.6, f"{d[i, FULL]['wcr']:.2f}%", color=RED, weight="bold")


def lossbars(f, d, top, pitch):
    for i in range(3):
        ax = axes(f, LEFT + STEP * i, top, LEN, 4 * pitch)
        ax.set(xlim=(0, 10), ylim=(3.5, -0.5))
        ax.set_xticks((0, 5, 10))
        if i == 1:
            # Match the bottom axis style in Figures 5 and 6. The caption defines
            # the loss as an absolute difference in WCR, in percentage points.
            ax.set_xlabel("WCR loss (%)", fontsize=TXT, labelpad=2.3, color=INK)
        ax.set_yticks(range(4), labels=[NAME[m] for m in ROWS] if i == 0 else [""] * 4)
        ax.set_axisbelow(True)

        peak = max(ROWS, key=lambda m: d[i, m]["loss"])
        for j, m in enumerate(ROWS):
            x = d[i, m]["loss"]
            assert 0 < x <= 10
            bar = ax.barh(j, x, height=0.78, color=FILL[m], edgecolor="none", linewidth=0)[0]
            bar.set_gid(f"loss-{i}-{j}")
            inside = x * LEN / 10 >= 21.5
            ax.annotate(
                f"{x:.2f}",
                (x, j),
                xytext=(-2.1 if inside else 2.1, -0.62),
                ha="right" if inside else "left",
                va="center",
                textcoords="offset points",
                fontsize=SMALL,
                color="white" if (m == FUTURE and inside) else INK,
                weight="bold" if m == peak else "normal",
                gid=f"lossval-{i}-{j}",
                zorder=5,
            )


def compact(d):
    f = canvas(120)
    head(f, d, 7)
    lossbars(f, d, 29.5, 15.25)
    return f


def save(f, out):
    for fmt, meta in [("pdf", {"CreationDate": None}), ("svg", {"Date": None}), ("png", {})]:
        f.savefig(out.with_suffix("." + fmt), metadata=meta)
    plt.close(f)


def export(d):
    with (OUT / "figure7_data.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "budget",
                "time_s",
                "energy_kJ",
                "method",
                "n",
                "mean_WCR_percent",
                "loss_vs_Proposed_pp",
                "lower_n",
                "unchanged_n",
                "higher_n",
                "lower_percent",
                "unchanged_percent",
                "higher_percent",
            ]
        )
        for i, (title, t, e) in enumerate(BUDGETS):
            for m in (FULL, *ROWS):
                v = d[i, m]
                counts = [v[k] for k in OUTCOMES] + [v[k + "_pct"] for k in OUTCOMES]
                writer.writerow(
                    [title, t, e, NAME[m], v["n"], v["wcr"], v["loss"]]
                    + (counts if m != FULL else [""] * 6)
                )


if __name__ == "__main__":
    data = compute()
    save(compact(data), OUT / "figure7")
    export(data)
