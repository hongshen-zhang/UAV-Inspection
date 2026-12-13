"""Read locally generated mission outputs and check the paired study design."""

import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from .inputs import study_config, study_points, study_seeds

PALETTE = json.loads(Path(__file__).with_name("palette.json").read_text(encoding="utf-8"))
METHODS = list(PALETTE["method_colors"])
PRO, DP = "Proposed", "Mean-workload DP"


def groups(folder, study):
    """Group by point and method. Retain every seed, including zero rewards."""
    path = folder / "data" / "results.csv"
    design = study_config(study)
    points = study_points(study)
    records = defaultdict(dict)
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            point, method, seed = round(float(row["point"]), 6), row["method"], int(row["seed"])
            group = records[point, method]
            if seed in group:
                raise ValueError(f"Duplicate {point}, {method}, {seed} in {path}")
            weight, total = float(row["weighted_completed"]), float(row["total_weight"])
            if not 0 <= weight <= total or total != 140:
                raise ValueError(f"Invalid completed priority for {point}, {method}, {seed}")
            group[seed] = (
                weight,
                float(row["final_time_s"]) / float(row["t_max_s"]),
                float(row["final_energy_kj"]) / float(row["e_max_kj"]),
            )
    if set(records) != {(p, m) for p in points for m in design["methods"]}:
        raise ValueError(f"{path} must cover all points and methods for {study}.")
    for (point, method), rows in records.items():
        seeds = study_seeds(study, point)
        if set(rows) != set(seeds):
            raise ValueError(f"Incomplete paired seeds for {study}, {point}, {method}")
        records[point, method] = np.array([rows[s] for s in seeds])
    return np.array(points), records


def wcr(folder, n):
    x, records = groups(folder, f"Figure{n}")
    means = {
        m: np.array([records[t, m][:, 0].sum() * 100 / (140 * len(records[t, m])) for t in x])
        for m in METHODS
    }
    return x, means


def gaps(means):
    """Compare with the best benchmark separately at each point."""
    names = [m for m in METHODS if m != PRO]
    scores = np.vstack([means[m] for m in names])
    return means[PRO] - scores.max(axis=0), np.array(names)[scores.argmax(axis=0)]


def budgets(folder, n):
    x, records = groups(folder, f"Figure{n}")
    weights = np.array([[records[t, m][:, 0] for m in METHODS] for t in x])
    utilization = np.array([records[t, PRO][:, 1:].mean(axis=0) for t in x]).T * 100
    nominal = 1800 if n == 5 else 360
    return x, dict(
        mean=(weights / 140 * 100).mean(axis=2),
        util=utilization,
        idx=int(np.flatnonzero(x == nominal)[0]),
    )
