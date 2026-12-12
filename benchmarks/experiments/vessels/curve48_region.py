"""Compare each attachment separately on area-weighted surface probes."""

import csv

import igl
import numpy as np
from curve48_case import Mesh, dst, model, setup, tags
from hidden_score import probes

from viewsculpt.images import unit
from viewsculpt.mesh import normals


def regions(tag, p):
    cx, cz, angle, r, h, b, w = setup(tag)
    a = np.deg2rad(angle)
    u = (p[:, 0] - cx) * np.cos(a) + (p[:, 2] - cz) * np.sin(a)
    v = (p[:, 2] - cz) * np.cos(a) - (p[:, 0] - cx) * np.sin(a)
    if tag == "loop":
        v += 0.037
    if tag == "offset":
        v -= 0.052
    return [
        (abs(u - r) < w) & (np.hypot(v, p[:, 1] - h - sign * b) < 1.7 * w)
        for sign in (1, -1)
    ]


def measure(m, p):
    dist, ids, q = igl.point_mesh_squared_distance(p, m.vertices, m.faces)
    tri = m.faces[ids]
    weights = igl.barycentric_coordinates(q, *m.vertices[tri.T])
    normal = unit((normals(m.vertices, m.faces)[tri] * weights[:, :, None]).sum(1))
    return np.sqrt(dist) * 96, normal


def evaluate(tag):
    gt = model(tag)
    p, visible = probes(gt, 91671, 100000)
    high, low = regions(tag, p)
    assert high.sum() > 100 and low.sum() > 100
    _, normal = measure(gt, p)
    for stage, suffix in [(47, "-before"), (48, "")]:
        m = Mesh.load(dst / f"{tag}{suffix}.glb")
        d, n = measure(m, p)
        err = np.degrees(np.arccos((n * normal).sum(1).clip(-1, 1)))
        for key, mask in [
            ("upper", high),
            ("lower", low),
            ("both", high | low),
            ("remaining", ~(high | low)),
            ("visible", visible),
            ("hidden", ~visible),
        ]:
            assert mask.any()
            yield [
                tag,
                stage,
                key,
                int(mask.sum()),
                d[mask].mean(),
                np.percentile(d[mask], 95),
                err[mask].mean(),
                np.percentile(err[mask], 95),
            ]


if __name__ == "__main__":
    with (dst / "regions.csv").open("w") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "tag",
                "version",
                "region",
                "count",
                "distance_px",
                "p95_px",
                "normal_deg",
                "p95_deg",
            ]
        )
        for tag in tags:
            w.writerows(evaluate(tag))
            f.flush()
