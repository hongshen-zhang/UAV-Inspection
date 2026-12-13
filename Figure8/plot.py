"""Draw Figure 8 from paired missions."""

from pathlib import Path
import numpy as np
import csv, math, os, tempfile

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "coastal-figure8-mpl"))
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
from simulation.current.results import PALETTE as P
from simulation.current.inputs import BOOTSTRAP_SEED, BOOTSTRAP_REPLICATES, SEED_START

DATA = HERE / "data"
PRO, DP = "Proposed", "Mean-workload DP"
METHODS = [PRO, DP]
NAMES = {PRO: "Proposed", DP: "No uncertainty model"}
L = list(range(1, 12))
CAPS = (7, 9, 11)
W = P["width_pt"]
H = 284
XLABEL = "Candidate cap L"
INK, AX, GRID = P["ink"], "#7A7E7C", "#DFE4E5"
RGB = {k: tuple(P["method_colors"][k]["sRGB"]) for k in METHODS}
RED = RGB[PRO]
ALPHA = P["figure4_style"]["histogram_and_swatch_alpha"]
C = {k: (*v, ALPHA) for k, v in RGB.items()}
FONT = "Times New Roman"
FS, NUM, XT = 8.75, 8.15, 9.60
for weight in ("normal", "bold"):
    findfont(FontProperties(family=FONT, weight=weight), fallback_to_default=False)
mpl.rcParams.update(
    {
        "font.family": FONT,
        "font.size": FS,
        "axes.labelsize": FS,
        "xtick.labelsize": FS,
        "ytick.labelsize": FS,
        "legend.fontsize": NUM,
        "text.color": INK,
        "axes.labelcolor": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
        "svg.hashsalt": "coastal-cap",
        "savefig.facecolor": "white",
        "savefig.dpi": 360,
        "figure.dpi": 144,
        "pdf.compression": 8,
    }
)


def read(file):
    with open(DATA / file, "rt", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(filename, header, records):
    with (OUT / filename).open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(records)


def resample_weights(n, audit):
    """Each row counts how often a mission seed appears in a bootstrap sample."""
    rng = np.random.default_rng(audit["bootstrap_seed"])
    draws = audit["bootstrap_replicates"]
    for start in range(0, draws, 400):
        size = min(400, draws - start)
        sample = rng.integers(0, n, (size, n))
        ix = sample + n * np.arange(size)[:, None]
        yield np.bincount(ix.ravel(), minlength=size * n).reshape(size, n).astype(float)


def analyse():
    audit = dict(bootstrap_seed=BOOTSTRAP_SEED, bootstrap_replicates=BOOTSTRAP_REPLICATES)
    # Align every column by mission seed, including failures. No sorting on outcomes.
    shape = (len(L), len(METHODS))
    wcr = np.full((300, *shape), np.nan)
    elapsed = np.full((30, *shape), np.nan)
    counts = np.zeros_like(elapsed)
    failures = np.zeros(shape, dtype=int)
    for r in read("results.csv"):
        s, i, j = int(r["seed"]) - SEED_START, L.index(int(r["L"])), METHODS.index(r["method"])
        assert 0 <= s < 300 and np.isnan(wcr[s, i, j])
        assert (float(r["total_weight"]), float(r["t_max_s"]), float(r["e_max_kj"])) == (140, 1800, 360)
        wcr[s, i, j] = float(r["weighted_completed"]) / 140 * 100
        failures[i, j] += int(r["return_success"]) == 0
    for r in read("timing.csv"):
        s, i, j = int(r["seed"]) - SEED_START, L.index(int(r["L"])), METHODS.index(r["method"])
        assert 0 <= s < 30 and np.isnan(elapsed[s, i, j])
        assert (float(r["time_budget_s"]), float(r["energy_budget_kj"]), int(r["warmups"])) == (
            1800,
            360,
            3,
        )
        elapsed[s, i, j] = float(r["task_decision_total_ms"])
        assert math.isclose(
            elapsed[s, i, j],
            float(r["total_selection_ms"]) + float(r["total_execution_ms"]),
            abs_tol=1e-8,
        )
        counts[s, i, j] = int(r["task_decision_count"])
    assert np.isfinite(wcr).all() and np.isfinite(elapsed).all() and (counts > 0).all()
    # A common resample of the paired seeds preserves covariance between methods.
    # Timing uses a ratio of totals in each resample of the timed missions.
    w_draw = np.concatenate(
        [k @ wcr.reshape(300, -1) / 300 for k in resample_weights(300, audit)]
    ).reshape(-1, *shape)
    t_draw = np.concatenate(
        [
            (k @ elapsed.reshape(30, -1)) / (k @ counts.reshape(30, -1))
            for k in resample_weights(30, audit)
        ]
    ).reshape(-1, *shape)
    g_draw = w_draw[:, :, 0] - w_draw[:, :, 1]
    w_avg = wcr.mean(axis=0)
    t_avg = elapsed.sum(axis=0) / counts.sum(axis=0)
    g_avg = (wcr[:, :, 0] - wcr[:, :, 1]).mean(axis=0)

    def stats(mean, draws):
        lo, hi = np.quantile(draws, [0.025, 0.975], axis=0)
        return np.stack((mean, lo, hi), axis=-1)

    w, t, g = stats(w_avg, w_draw), stats(t_avg, t_draw), stats(g_avg, g_draw)
    rows = []
    gains = []
    for i, cap in enumerate(L):
        gains.append([cap, *g[i], 300])
        for j, m in enumerate(METHODS):
            ndec = int(counts[:, i, j].sum())
            rows.append([cap, NAMES[m], *w[i, j], *t[i, j], 300, 30, ndec, failures[i, j]])
    write_csv(
        "figure8.csv",
        [
            "L",
            "method",
            "mean_WCR_percent",
            "WCR_95low_percent",
            "WCR_95high_percent",
            "ms_per_decision",
            "ms_95low",
            "ms_95high",
            "missions",
            "timed_missions",
            "decisions",
            "return_failures",
        ],
        rows,
    )
    write_csv(
        "figure8_paired.csv",
        ["L", "WCR_gain_pp", "paired_95low_pp", "paired_95high_pp", "paired_missions"],
        gains,
    )
    print(
        "Gain at L=9 (percentage points):",
        g[8],
        "decision time ratio (9 vs 7):",
        t[8, 0, 0] / t[6, 0, 0],
    )
    # A separate contrast across caps for the proposed method, reported in the console.
    delta = stats((wcr[:, 8, 0] - wcr[:, 6, 0]).mean(), w_draw[:, 8, 0] - w_draw[:, 6, 0])
    print("Proposed at L=9 minus L=7 (percentage points, estimate and 95% CI):", delta)
    return (
        {m: w[:, j, :] for j, m in enumerate(METHODS)},
        {m: t[:, j, :] for j, m in enumerate(METHODS)},
        g,
    )


def axes(f, letter, top, height, ylabel, yticks, ylim, log=False):
    a = f.add_axes([30.5 / W, 1 - (top + height) / H, 213 / W, height / H])
    f.text(
        (2.6 if letter == "a" else 1.8) / W,
        1 - (top + 2) / H,
        letter,
        va="center",
        fontsize=FS,
        weight="bold",
    )
    a.spines[["top", "right"]].set_visible(False)
    for side in ["left", "bottom"]:
        a.spines[side].set_color(AX)
        a.spines[side].set_linewidth(0.72)
    a.tick_params(which="major", direction="out", width=0.96, length=2.7, pad=1.65, labelsize=FS)
    a.tick_params(axis="x", which="major", width=1.02, length=3.0, labelsize=XT, labelbottom=True)
    a.set_xlabel(XLABEL, fontsize=FS, labelpad=2.3)
    a.set_xticks(L)
    a.set_xlim(0.7, 11.3)
    if log:
        a.set_yscale("log", base=10)
    a.set_axisbelow(True)
    a.grid(axis="y", lw=0.38, color=GRID)
    a.set_yticks(yticks)
    a.set_ylim(ylim)
    a.set_ylabel(ylabel, fontsize=FS, labelpad=2.5)
    a.yaxis.set_label_coords(-0.093, 0.5)
    a.minorticks_off()
    return a


def labels(a, x, y, s, dx=0, dy=9, align="center", color=RED, bold=False, size=NUM):
    return a.annotate(
        s,
        (x, y),
        xytext=(dx, dy),
        textcoords="offset points",
        ha=align,
        va="center",
        fontsize=size,
        color=color,
        weight="bold" if bold else "normal",
        annotation_clip=False,
        zorder=35,
    )


def symbol(m, legend=False):
    pro = m == PRO
    return dict(
        marker="o" if pro else "s",
        ms=4.2 if legend else (3.76 if pro else 3.25),
        mew=(0.95 if pro else 0.87) if legend else (1 if pro else 0.80),
        mfc="white",
        mec=C[m],
        ls="none",
    )


def legend(a, x, y, cols=2, loc="center"):
    key = a.legend(
        [Line2D([], [], **symbol(m, True)) for m in METHODS],
        [NAMES[m] for m in METHODS],
        loc=loc,
        bbox_to_anchor=(x, y),
        ncol=cols,
        frameon=False,
        borderaxespad=0,
        borderpad=0.24,
        prop={"size": NUM, "family": FONT},
        labelcolor=INK,
        labelspacing=0.28,
        columnspacing=1.15,
        handlelength=0.77,
        handletextpad=0.45,
    )
    key.get_texts()[0].set_weight("bold")
    key.set_zorder(37)
    return key


def bands(a, stats):
    for m in [DP, PRO]:
        a.fill_between(
            L,
            stats[m][:, 1],
            stats[m][:, 2],
            facecolor=RGB[m],
            edgecolor="none",
            alpha=0.155 if m == PRO else 0.235,
            linewidth=0,
            zorder=3,
        )


def curves(a, stats, ring=False):
    for m in (DP, PRO):
        y = stats[m][:, 0]
        a.plot(L, y, lw=1.48 if m == PRO else 0.85, color=C[m], zorder=9 if m == PRO else 8)
        if ring and m == PRO:
            a.plot(9, y[8], ls="none", marker="o", ms=9.6, mfc="white", mew=0, zorder=10)
            a.plot(9, y[8], ls="none", marker="o", ms=7.2, mfc="none", mew=0.90, mec=RED, zorder=16)
        a.plot(L, y, **symbol(m), zorder=12 if m == PRO else 11)


def masked(text, pad=1.3):
    text.set_bbox(dict(edgecolor="none", facecolor="white", pad=pad))


def performance(f, w, g, show_all):
    a = axes(f, "a", 5, 112, "Mean WCR (%)", [52, 56, 60, 64], (51, 65.8))
    pro, base = w[PRO][:, 0], w[DP][:, 0]
    bands(a, w)
    curves(a, w, ring=True)
    if show_all:
        key = legend(a, 0.012, 1.018, cols=1, loc="upper left")
        key.set_frame_on(True)
        key.get_frame().set(facecolor="white", alpha=1, edgecolor="none", linewidth=0)
    else:
        key = legend(a, 0.279, 0.505, cols=1, loc="center left")
        masked(key.get_texts()[1], 1.8)
    for cap in CAPS if show_all else (7, 9):
        i = cap - 1
        labels(
            a,
            cap,
            pro[i],
            f"{pro[i]:.2f}%",
            dx=-4 if cap == 11 else 0,
            dy=13.7 + (pro[8] - pro[i]) * 112 / 14.8 if show_all else 13.7,
            bold=cap == 9,
        )
    for cap in CAPS if show_all else (9,):
        i = cap - 1
        a.annotate(
            "",
            (cap, pro[i]),
            (cap, base[i]),
            arrowprops=dict(
                arrowstyle="<->",
                mutation_scale=7,
                lw=0.65,
                color="#596064",
                shrinkA=2.95,
                shrinkB=5.50 if cap == 9 else 3.0,
            ),
            zorder=17,
        )
        y = 58.6 if show_all else (pro[i] + base[i]) / 2
        masked(
            labels(
                a,
                cap,
                y,
                f"{g[i, 0]:+.2f} pp",
                dx=-4 if cap == 11 else 0,
                dy=0,
                color=INK,
                bold=cap == 9,
            ),
            1.7,
        )
        if not show_all:
            masked(labels(a, cap, base[i], f"{base[i]:.2f}%", dy=-15.2, color=INK), 0.9)
    return a


def runtime(f, t):
    b = axes(
        f, "b", 151, 105, "Decision time (ms)", [0.1, 1, 10, 100, 1000, 10000], (0.1, 29000), log=True
    )
    b.set_yticklabels(["0.1", "1", "10", "100", "1k", "10k"])
    # Place the note between the top two major grid lines on the log axis.
    b.text(
        1,
        math.sqrt(1000 * 10000),
        "Log scale",
        ha="left",
        va="center",
        fontsize=NUM,
        color=INK,
        gid="decision-time-log-scale",
    )
    bands(b, t)
    curves(b, t)
    pro = t[PRO][:, 0]
    for cap, dy in zip(CAPS, (12.9, 12.7, 9.5)):
        j = cap - 1
        labels(
            b,
            L[j],
            pro[j],
            f"{pro[j]:.2f}",
            dx=2.0 if j == 10 else -1.3,
            dy=dy,
            align="right" if j == 10 else "center",
            bold=j == 8,
        )
    return b


def panel_version(w, t, g, show_all=True):
    f = plt.figure(figsize=(W / 72, H / 72))
    a = performance(f, w, g, show_all)
    b = runtime(f, t)
    assert not a.get_shared_x_axes().joined(a, b)
    return f


def save(f, name):
    f.canvas.draw()
    for fmt, meta in [("pdf", {"CreationDate": None}), ("svg", {"Date": None}), ("png", {})]:
        f.savefig(OUT / f"{name}.{fmt}", metadata=meta)
    plt.close(f)


if __name__ == "__main__":
    data = analyse()
    save(panel_version(*data), "figure8")
