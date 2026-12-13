"""Figure 11. Read the full frequency grid and the fine execution-mode sweep."""

import csv
from pathlib import Path
import numpy as np
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
OUT = HERE / "reproduced"
OUT.mkdir(exist_ok=True)
from simulation.current.inputs import SEEDS, study_points
from simulation.current.results import PRO, DP, wcr, PALETTE as PAL
from simulation.current.plotting import canvas, panel, curves, inset_key, label, export, SIZE, RED, NAVY


def modes():
    points = study_points("Figure11b")
    groups = {x: {} for x in points}
    with (HERE / "data/detail/results.csv").open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            point, seed = round(float(row["point"]), 6), int(row["seed"])
            local, remote = int(row["local_actions"]), int(row["mec_actions"])
            assert row["method"] == PRO and seed not in groups[point]
            assert local + remote == int(row["completed_tasks"])
            groups[point][seed] = (local, remote)
    out = []
    for x, rows in groups.items():
        assert set(rows) == set(SEEDS)
        local, remote = np.sum(list(rows.values()), axis=0)
        total = local + remote
        out.append((x, 100 * local / total, 100 * remote / total))
    return np.array(out).T


def draw():
    x, d = wcr(HERE, 11)
    q, local, remote = modes()
    f = canvas(284)
    ticks = x[::2]
    name = "MEC CPU frequency (GHz)"
    a = panel(
        f,
        "a",
        5,
        142,
        "Mean WCR (%)",
        (0, 94),
        [0, 20, 40, 60, 80],
        x,
        ticks,
        name,
        [f"{t:.1f}" for t in ticks],
        pad=0.455,
    )
    marks = {
        "IO": [2, 7, 11, 14],
        "ADAPT": [1, 4, 7, 13],
        "Rollout": [1, 4, 10],
        "Weight Greedy": [0, 3, 6, 9, 12],
        "Mean-workload Greedy": [5, 8, 11, 14],
        DP: [2, 5, 10],
        "Distribution-aware Myopic": [0, 3, 6, 9, 13],
    }
    curves(a, x, d, 2.8, marks, offset=(-6, 8.9))
    inset_key(a)
    label(a, x[0], d[PRO][0], f"{d[PRO][0]:.2f}%", -1.4, 8.4, RED, "left")
    label(a, x[-1], d[PRO][-1], f"{d[PRO][-1]:.2f}%", 2.1, 8.4, RED, "right")
    ticks = q[::5]
    b = panel(
        f,
        "b",
        180,
        76,
        "Task share (%)",
        (0, 100),
        [0, 25, 50, 75, 100],
        q,
        ticks,
        name,
        [f"{t:.2f}" for t in ticks],
        pad=0.50,
    )
    composition(b, q, local, remote)
    return f


def composition(ax, q, local, mec):
    """The lower edge of each Local bar is the upper edge of its MEC bar."""
    pale, deep = [PAL["workload_style"]["heatmap_ramp"][j] for j in [1, 3]]
    ax.grid(False)
    for key, values, base, color in [
        ("Local", local, mec, pale),
        ("MEC", mec, np.zeros_like(mec), deep),
    ]:
        segments = ax.bar(q, values, width=0.02, bottom=base, color=color, linewidth=0)
        for j, segment in enumerate(segments):
            segment.set_gid(f"{key}-bar-{j}")
    ax.vlines(q[:-1] + 0.01, 0, 100, color="white", alpha=0.27, lw=0.36, zorder=2, gid="frequency-edges")
    label(ax, 2.454, 75, "Local", color=NAVY, weight="bold", size=SIZE, gid="local-label")
    label(ax, 2.756, 45, "MEC", color="white", weight="bold", size=SIZE, gid="mec-label")
    cross = np.flatnonzero(mec > 50)[0]
    for j in [cross - 1, cross, len(q) - 1]:
        end = j == len(q) - 1
        ax.plot(
            q[j],
            mec[j],
            ls="none",
            marker="o",
            mfc="white",
            mec=deep,
            ms=3.76,
            mew=1,
            clip_on=False,
            zorder=38,
            gid=f"share-{j}",
        )
        caption = f"{mec[j]:.1f}%" + ("" if end else f" at {q[j]:.2f} GHz")
        # Match the two horizontal gaps and tuck the last value below its marker.
        dx, dy, ha = (0.6, -7.8, "right") if end else (7.05, -0.8, "left")
        label(ax, q[j], mec[j], caption, dx, dy, "white", ha, gid=f"share-label-{j}")


if __name__ == "__main__":
    export(draw(), 11, OUT)
