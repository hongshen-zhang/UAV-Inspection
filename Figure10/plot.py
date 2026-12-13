"""Figure 10. Compare all methods and plot the gap to the best benchmark."""

from pathlib import Path
import numpy as np
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
OUT = HERE / "reproduced"
OUT.mkdir(exist_ok=True)
from simulation.current.results import PRO, DP, wcr, gaps
from simulation.current.plotting import (
    canvas,
    panel,
    curves,
    inset_key,
    marker,
    label,
    export,
    NOTE,
    INK,
    AXIS,
    RED,
    BLUE,
    NAVY,
)

MARKS = {
    9: {
        "IO": [2, 8, 16],
        "ADAPT": [0, 6, 10, 13, 16],
        "Rollout": [2, 5, 10, 15],
        "Weight Greedy": [1, 4, 9, 13],
        "Mean-workload Greedy": [4, 7, 12, 15],
        DP: [1, 5, 8, 11, 14],
        "Distribution-aware Myopic": [0, 3, 6, 9, 12],
    },
    10: {
        "IO": [3, 6, 10, 13],
        "ADAPT": [2, 6, 9, 12, 15],
        "Rollout": [3, 8, 12],
        "Weight Greedy": [1, 5, 9, 14],
        "Mean-workload Greedy": [4, 7, 11, 15],
        DP: [4, 10, 13],
        "Distribution-aware Myopic": [0, 5, 8, 11, 14],
        "Nearest Neighbor": list(range(1, 16)),
    },
}


def draw(n):
    x, d = wcr(HERE, n)
    gap, best = gaps(d)
    y = d[PRO]
    nine = n == 9
    f = canvas(284)
    xlabel = "Workload uncertainty multiplier" if nine else "Workload multiplier"
    # Match the frame of Figure 9. The Figure 10 data still begin at 0.125.
    ticks = np.arange(9) / 4
    axis = dict(x=ticks, ticks=ticks, xlabel=xlabel, labels=[f"{t:g}" for t in ticks], pad=0.26)
    if nine:
        ylim, yticks = ((0, 82), [0, 20, 40, 60, 80])
    else:
        ylim, yticks = ((0, 110), [0, 20, 40, 60, 80, 100])
    a = panel(f, "a", 5, 142, "Mean WCR (%)", ylim, yticks, **axis)
    offset = (-6, 8.9) if nine else (8, 9)
    curves(a, x, d, 1, MARKS[n], offset=offset)
    inset_key(a)
    if nine:
        a.text(
            0,
            75,
            "0 denotes fixed workloads",
            ha="left",
            va="center",
            fontsize=NOTE,
            color=INK,
            gid="zero-uncertainty",
            zorder=38,
        )
    else:
        a.get_ygridlines()[-1].set(color=AXIS, linestyle=(0, (2.2, 2.6)), linewidth=0.58)
    label(
        a,
        x[0],
        y[0],
        f"{y[0]:.2f}%",
        -1.4 if nine else 0,
        11.7 if nine else 7.8,
        RED,
        "left" if nine else "center",
        bbox=dict(facecolor="white", edgecolor="none", pad=0.34),
    )
    label(
        a,
        x[-1],
        y[-1],
        f"{y[-1]:.2f}%",
        2.1,
        8.7 if nine else 11.3,
        RED,
        "right",
        bbox=dict(facecolor="white", edgecolor="none", pad=0.34),
    )
    lim, tks = ((-3.8, 10.1), [-3, 0, 3, 6, 9]) if nine else ((-1.6, 7.5), [0, 2, 4, 6])
    b = panel(f, "b", 180, 76, "WCR gap (pp)", lim, tks, **axis)
    b.get_ygridlines()[tks.index(0)].set(color=AXIS, linewidth=0.72)
    b.plot(x, gap, lw=1.15, color=BLUE, gid="gap")
    for i, (t, h, m) in enumerate(zip(x, gap, best)):
        b.plot(t, h, **marker(m, True), gid=f"gap-{i}")
    if nine:
        tags = [
            (0, 5, -1, "left"),
            (2, -4, 8, "center"),
            (8, -4, 8.5, "center"),
            (14, 0, 7.8, "center"),
            (16, 3, -8, "right"),
        ]
    else:
        tags = [
            (0, 0, -7.9, "center"),
            (2, 0, 8, "center"),
            (5, -2, 8, "center"),
            (7, 2, 8.5, "center"),
            (15, 3, -7.6, "right"),
        ]
    for i, dx, dy, ha in tags:
        label(
            b,
            x[i],
            gap[i],
            f"{gap[i]:+.2f}".replace("-", "−"),
            dx,
            dy,
            NAVY,
            ha,
            weight="bold" if x[i] == 1 else "normal",
            bbox=dict(facecolor="white", edgecolor="none", pad=0.34),
        )
    b.text(
        0.975,
        0.135 if nine else 0.275,
        "Proposed − best benchmark",
        transform=b.transAxes,
        ha="right",
        va="center",
        fontsize=NOTE,
        color=INK,
    )
    return f


if __name__ == "__main__":
    export(draw(10), 10, OUT)
