"""Quantify remaining errors on the attachment, including hard outliers."""

import csv
import sys

import numpy as np
from grip_case import Mesh, model, out
from hidden_score import distances, probes


def region(tag):
    ref = model(tag)
    p, seen = probes(ref, 91671, 100000)
    clearance = (
        np.hypot(p[:, 0] - 0.119, p[:, 2] + 0.061) - 0.402
        if tag == "case"
        else np.hypot(p[:, 0] + 0.163, p[:, 2] - 0.043)
        - (0.504 if tag == "jug" else 0.453)
    )
    handle = clearance > (0.006 if tag == "jug" else 0.007)
    cx, cz = (0.119, -0.061) if tag == "case" else (-0.163, 0.043)
    a = np.deg2rad({"case": 153, "back": -54, "turn": 32}.get(tag, 0))
    angle = np.arctan2(p[:, 2] - cz, p[:, 0] - cx) - a
    wall = (abs(clearance) < 0.004) & (abs(p[:, 1]) < 0.1)
    ds = []
    for stage in ["-before", ""]:
        obj = Mesh.load(out / f"release/{tag}{stage}.glb")
        ds.append(distances(obj, p))

    for k, m in [
        ("wall_under", wall & (np.cos(angle) > 0.98)),
        ("wall_opposite", wall & (np.cos(angle) < -0.98)),
        ("visible", seen),
        ("hidden", ~seen),
        ("handle", handle),
        ("joint", handle & (clearance < 0.055)),
        ("outer", clearance >= 0.055),
        ("handle_hidden", handle & ~seen),
    ]:
        if m.any():
            yield [
                tag,
                k,
                int(m.sum()),
                *[
                    float(v)
                    for d in ds
                    for v in (d[m].mean(), np.percentile(d[m], 95), d[m].max())
                ],
            ]


if __name__ == "__main__":
    with (out / "release/regions.csv").open("w") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "tag",
                "region",
                "count",
                "mean39",
                "p95_39",
                "max39",
                "mean40",
                "p95_40",
                "max40",
            ]
        )
        for tag in sys.argv[1:]:
            w.writerows(region(tag))
