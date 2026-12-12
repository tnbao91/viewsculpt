"""Quantify remaining errors on the attachment, including hard outliers."""

import csv
import sys

import numpy as np
from handle_case import Mesh, model, out
from hidden_score import distances, probes


def region(tag):
    ref = model(tag)
    p, seen = probes(ref, 91671, 100000)
    handle = np.hypot(p[:, 0] + 0.163, p[:, 2] - 0.043) > (
        0.51 if tag == "jug" else 0.46
    )
    ds = []
    for stage in ["-before", ""]:
        obj = Mesh.load(out / f"release/{tag}{stage}.glb")
        ds.append(distances(obj, p))
    np.testing.assert_allclose(ds[0][handle], ds[1][handle], atol=1e-6)
    for k, m in [
        ("visible", seen),
        ("hidden", ~seen),
        ("handle", handle),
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
                "mean38",
                "p95_38",
                "max38",
                "mean39",
                "p95_39",
                "max39",
            ]
        )
        for tag in sys.argv[1:]:
            w.writerows(region(tag))
