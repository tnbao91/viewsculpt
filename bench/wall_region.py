"""Independent radial profiles through the handle opening on exported triangles."""

import csv
import json

import igl
import numpy as np
from hidden_score import distances, probes
from wall_case import Mesh, model, out

tags = ["jug", "case", "back", "turn", "cup", "short", "groove", "ridge"]
dst = out / "release"


def setup(tag):
    cx, cz = (
        (0.119, -0.061)
        if tag in ("case", "short", "groove", "ridge")
        else (-0.163, 0.043)
    )
    angle = {"cup": 0, "turn": 32, "back": -54, "jug": 0, "short": 121}.get(tag, 153)
    r = {"cup": 0.453, "turn": 0.453, "back": 0.453, "jug": 0.504, "short": 0.441}.get(
        tag, 0.402
    )
    return cx, cz, angle, r


def profile(o, tag):
    cx, cz, angle, r = setup(tag)
    y, t = np.meshgrid(
        np.arange(-8, 9), np.deg2rad(angle + np.linspace(-50, 50, 201)), indexing="ij"
    )
    dirs = np.c_[np.cos(t.ravel()), np.zeros(t.size), np.sin(t.ravel())]
    start = (
        dirs * (r * 96 + 7)
        + np.c_[np.full(t.size, cx * 96), y.ravel(), np.full(t.size, cz * 96)]
    )
    tree = igl.AABB()
    v = o.vertices * 96
    tree.init(v, o.faces)
    # A ray exactly on a shared triangle edge can miss the near wall.
    distances = []
    for dy in (-0.001, 0, 0.001):
        ids, d, _ = tree.intersect_ray_first(v, o.faces, start + [0, dy, 0], -dirs)
        distances.append(np.where(ids >= 0, d, np.inf))
    d = np.median(distances, axis=0)
    assert np.all(np.isfinite(d)) and d.max() < r * 96
    return (7 - d).reshape(y.shape)


def write():
    data = {}
    with (dst / "regions.csv").open("w") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "tag",
                "region",
                "count",
                "mean40",
                "p95_40",
                "max40",
                "mean41",
                "p95_41",
                "max41",
            ]
        )
        for tag in tags:
            cx, cz, angle, r = setup(tag)
            objs = [
                model(tag),
                Mesh.load(dst / f"{tag}-before.glb"),
                Mesh.load(dst / f"{tag}.glb"),
            ]
            rad = np.stack([profile(o, tag) for o in objs])
            data[tag] = rad.round(4).tolist()
            print(
                tag,
                "center",
                rad[:, 8, 100].round(3),
                "range",
                rad.min(),
                rad.max(),
                flush=True,
            )
            p, seen = probes(objs[0], 91671, 100000)
            ds = [distances(o, p) for o in objs[1:]]
            theta = np.arctan2(p[:, 2] - cz, p[:, 0] - cx) - np.deg2rad(angle)
            delta = np.hypot(p[:, 0] - cx, p[:, 2] - cz) - r
            wall = (abs(delta) < (0.06 if tag in ("groove", "ridge") else 0.004)) & (
                abs(p[:, 1]) < 0.1
            )
            for key, ok in [
                ("wall_under", wall & (np.cos(theta) > 0.98)),
                ("wall_opposite", wall & (np.cos(theta) < -0.98)),
                ("outer", delta >= 0.055),
                ("visible", seen),
                ("hidden", ~seen),
            ]:
                assert ok.any()
                w.writerow(
                    [
                        tag,
                        key,
                        int(ok.sum()),
                        *[
                            float(v)
                            for d in ds
                            for v in (
                                d[ok].mean(),
                                np.percentile(d[ok], 95),
                                d[ok].max(),
                            )
                        ],
                    ]
                )
    (out / "profiles.json").write_text(json.dumps(data, separators=(",", ":")))


if __name__ == "__main__":
    write()
