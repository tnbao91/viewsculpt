"""Aggregate only paired novel views. Missing outputs remain separate failures."""

import csv

import numpy as np
from freeform_review import controls, root

with (root / "views.csv").open() as f:
    rows = list(csv.DictReader(f))
for group in [
    controls,
    ["spot", "max-planck", "horse"],
    ["igea"],
    ["horse-up"],
    ["armadillo"],
]:
    values = {}
    for r in rows:
        if r["case"] in group and r["group"] == "novel":
            key = (r["case"], r["angle"])
            values.setdefault(r["version"], {})[key] = [
                float(r[k])
                for k in ["iou", "depth", "normal", "detail_corr", "detail_mae"]
            ]
    print(group)
    arr = []
    for version, table in values.items():
        assert len(table) == 12 * len(group)
        a = np.array([table[k] for k in sorted(table)])
        arr.append(a)
        print(version, len(a), np.mean(a, 0), "worst iou", min(a[:, 0]))
    if len(arr) == 2:
        print("improved", ((arr[1] - arr[0]) * [1, -1, -1, 1, -1] > 0).sum(0))
for tag in ["spot", "max-planck", "horse", "horse-up", "armadillo", "igea"]:
    selected = [r for r in rows if r["case"] == tag and r["version"] == "audit.13"]
    if selected:
        for group in ["input", "novel"]:
            items = [r for r in selected if r["group"] == group]
            worst = min(items, key=lambda r: float(r["iou"]))
            print(
                tag,
                group,
                "avg",
                round(np.mean([float(r["iou"]) for r in items]), 5),
                "worst",
                worst["angle"],
                worst["iou"],
                "miss/extra",
                worst["missing"],
                worst["extra"],
            )
