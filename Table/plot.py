"""Table IV. Compute the confidence interval across 30 priority assignments."""

from pathlib import Path
import sys

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties, findfont
import numpy as np
from scipy.stats import t

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from simulation.current.results import groups, METHODS

LABELS = {"Rollout": "Rollout [30]", "IO": "IO [31]", "ADAPT": "ADAPT [32]"}


def statistics():
    points, records = groups(HERE, "Table4")
    rows = []
    for method in METHODS:
        # Each priority assignment has ten paired workload realizations.
        values = np.array([records[p, method][:, 0].mean() * 100 / 140 for p in points])
        mean = values.mean()
        margin = t.ppf(0.975, len(values) - 1) * values.std(ddof=1) / np.sqrt(len(values))
        rows.append((method, mean, mean - margin, mean + margin))
    return sorted(rows, key=lambda row: -row[1])


def draw(rows):
    font = "Times New Roman"
    for weight in ("normal", "bold"):
        findfont(FontProperties(family=font, weight=weight), fallback_to_default=False)
    mpl.rcParams.update({"font.family": font, "font.size": 8, "pdf.fonttype": 42})
    w, h = 251, 111
    fig = plt.figure(figsize=(w / 72, h / 72))
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, w), ylim=(h, 0))
    ax.set_axis_off()
    for height, width in [(1, 0.68), (14, 0.42), (110, 0.68)]:
        ax.axhline(height, color="black", lw=width)

    def line(y, fields, header=False, best=False):
        for col, (x, value) in enumerate(zip((0.5, 149, 222), fields)):
            ax.text(
                x,
                y,
                value,
                ha="center" if col else "left",
                va="center",
                weight="bold" if header or (best and col == 1) else "normal",
            )

    line(7.6, ("Method", "Mean WCR (%)", "95% CI (%)"), header=True)
    for index, (method, mean, lo, hi) in enumerate(rows):
        fields = (LABELS.get(method, method), f"{mean:.2f}", f"[{lo:.2f}, {hi:.2f}]")
        print(*fields)
        line(20.8 + index * 10.3, fields, best=index == 0)
    out = HERE / "reproduced"
    out.mkdir(exist_ok=True)
    fig.savefig(out / "table.pdf", metadata={"CreationDate": None})
    plt.close(fig)


if __name__ == "__main__":
    draw(statistics())
