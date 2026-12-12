"""Independent radial profiles at the feature on exported triangles."""

import csv
import json

import igl
import numpy as np
from fair44_case import Mesh, fresh, model, out
from hidden_score import distances, probes
from tilt_case import angles, cases

tags = [
    "lean",
    "slot",
    "ridge",
    "groove",
    "slant",
    "diagonal",
    "oval",
    "scoop",
    "bump",
    *fresh,
    "dimple",
    "paint",
    "button",
]
dst = out / "release"
levels = dict(dimple=9.792, paint=9.792, button=-5.088, slant=-9.216)


levels.update({k: v[3] * 96 for k, v in cases.items()})


levels.update({k: v[1] * 96 for k, v in fresh.items()})


def setup(tag):
    if tag in fresh:
        return 0.083, -0.049, fresh[tag][0], 0.463
    if tag in angles:
        return -0.048, 0.091, angles[tag], 0.516
    return 0.119, -0.061, 153, 0.402


def profile(o, tag):
    cx, cz, angle, r = setup(tag)
    y, t = np.meshgrid(
        np.arange(-8, 9) + levels.get(tag, 0),
        np.deg2rad(angle + np.linspace(-50, 50, 201)),
        indexing="ij",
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
                "mean43",
                "p95_43",
                "max43",
                "mean44",
                "p95_44",
                "max44",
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
            wall = (abs(delta) < 0.13) & (abs(p[:, 1] * 96 - levels.get(tag, 0)) < 12)
            for key, ok in [
                ("feature", wall & (np.cos(theta) > 0.98)),
                ("wall_opposite", wall & (np.cos(theta) < -0.98)),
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
