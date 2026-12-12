"""Use exported mesh scores, including failures on disconnected components."""

import csv
import json
import sys

import numpy as np
from edge49_review import save
from general57 import root, tags
from general57_fresh import fresh
from general57_pose import poses

dst = root / "release"
rotated = [t + "-256" for t in poses]


def read(p):
    return list(csv.DictReader(p.open()))


def summary(group):
    scores = []
    views = []
    for t in group:
        for k in ["standard", "final"]:
            rows = read(root / t / f"{k}-views.csv")
            assert len(rows) == 17
            views += rows
            item = read(root / t / f"{k}-score.csv")[0]
            meta = json.loads((root / t / f"{k}.json").read_text())
            item["selected"] = meta.get("multiview", {}).get("selected", "classic")
            item["size"] = meta["size"]
            scores.append(item)
    print(len(group), sum(r["selected"] == "joint" for r in scores))
    for field in [
        "parts",
        "pairs",
        "input_xor",
        "input_iou",
        "input_depth_mae",
        "novel_xor",
        "novel_iou",
        "novel_depth_mae",
        "novel_normal_deg",
    ]:
        a = np.array([float(r[field]) for r in scores]).reshape(-1, 2)
        x, y = a.mean(0)
        print(
            field,
            round(x, 5),
            round(y, 5),
            round(100 * (y / x - 1), 2) if x else None,
            sum(a[:, 0] > a[:, 1]),
            sum(a[:, 0] < a[:, 1]),
            [
                t
                for t, (b, c) in zip(group, a)
                if c > b
                and field in ["novel_depth_mae", "novel_xor", "novel_normal_deg"]
            ],
        )
    for key in ["standard", "final"]:
        sub = [r for r in scores if r["mode"] == key]
        print(
            key,
            "intersections",
            sum(int(r["pairs"]) for r in sub),
            sum(int(r["pairs"]) > 0 for r in sub),
            "multiple",
            [r["tag"] for r in sub if r["parts"] != "1"],
            "bad volume",
            [r["tag"] for r in sub if r["volume"] != "True"],
        )
    for metric in ["depth_mae", "normal_deg", "xor"]:
        vals = np.array(
            [float(r[metric]) for r in views if r["group"] == "novel"]
        ).reshape(len(group), 2, 12)
        diff = vals[:, 1] - vals[:, 0]
        print(
            metric, "novel views", np.sum(diff < -1e-5), np.sum(diff > 1e-5), diff.max()
        )
    return scores, views


if __name__ == "__main__":
    scores, views = summary(tags + fresh)
    save(dst / "scores.csv", scores)
    save(dst / "views.csv", views)
    summary(fresh)
    if "rotate" in sys.argv:
        scores, views = summary(rotated)
        save(dst / "pose-scores.csv", scores)
        save(dst / "pose-views.csv", views)
