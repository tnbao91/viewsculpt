"""Held-out geometry, independent samples and repeatable coverage checks."""

import csv
import json
import sys

import igl
import numpy as np
import trimesh
from body_build import verify
from hidden_holdout import table
from hidden_score import Mesh, distances, probes, root, truth
from transfer_review import names, samples

from viewsculpt.mesh import rotation
from viewsculpt.metrics import score

dst = root / "release"


def baseline(tag):
    p = dst.parent / f"{tag}-0.glb"
    return p if p.exists() else root / f"{tag}-0.glb"


def target(tag):
    if tag in ("wide", "bent", "ridge"):
        from inner_blind import fixture

        return fixture(tag)
    return table(tag == "pads") if tag in ("table", "pads") else truth(tag)


def validate_rays(obj, pts, seen):
    tree = igl.AABB()
    v = obj.vertices * 96
    tree.init(v, obj.faces)
    observed = np.zeros(len(pts), bool)
    for name in names:
        direction = np.tile(rotation(name)[2], (len(pts), 1))
        d = tree.intersect_ray_first(
            v, obj.faces, pts * 96 + 288 * direction, -direction
        )[1]
        observed |= abs(d - 288) < 1.0e-5
    return int(np.sum(seen != observed))


def compare(tag, orientation_mesh=None):
    ref = target(tag)
    a = Mesh.load(baseline(tag))
    b = Mesh.load(dst / f"{tag}.glb")
    info = json.loads((dst / f"{tag}.json").read_text()).get("inner", {})
    stats = verify(b, None)
    identical = np.array_equal(a.faces, b.faces)

    def cross(m):
        x, y, z = m.vertices[m.faces.T]
        return np.cross(y - x, z - x)

    orig = a if orientation_mesh is None else orientation_mesh
    if orientation_mesh is not None:
        assert np.array_equal(orig.faces, b.faces)
    ratio = (
        float(np.min((cross(orig) * cross(b)).sum(1) / (cross(orig) ** 2).sum(1)))
        if identical
        else None
    )
    if identical:
        assert ratio > 0.249
    refs = dict(samples(ref))
    before = dict(samples(a))
    after = dict(samples(b))
    views = []
    for k, pair in refs.items():
        u = before[k]
        v = after[k]
        mask = np.isfinite(u[0])
        delta = np.sum(mask != np.isfinite(v[0]))
        if k in names and identical:
            assert delta == 0
        for ver, p in [("old", u), ("new", v)]:
            stats_view = score(pair, p)
            fg = np.isfinite(p[0])
            gt = np.isfinite(pair[0])
            views.append(
                dict(
                    tag=tag,
                    angle=k,
                    group="input" if k in names else "novel",
                    version=ver,
                    changed=delta,
                    missing=(gt & ~fg).sum(),
                    extra=(fg & ~gt).sum(),
                    **{
                        key: stats_view[key]
                        for key in ["iou", "depth_mae", "normal_deg"]
                    },
                )
            )
    rows = []
    for seed in [1729, 8047]:
        p, s = probes(ref, seed)
        mismatch = validate_rays(ref, p, s)
        if mismatch > 1:
            raise ValueError(f"Visibility disagreement {tag} {seed} {mismatch}")
        row = dict(
            tag=tag,
            seed=seed,
            selected=info.get("selected", False),
            centers=info.get("centers", ""),
            same_faces=identical,
            min_dot=ratio,
            hidden=int((~s).sum()),
            disagree=mismatch,
            **stats,
        )
        for ver, obj in [("old", a), ("new", b)]:
            d = distances(obj, p)
            q = trimesh.sample.sample_surface(
                trimesh.Trimesh(obj.vertices, obj.faces, process=False),
                len(p),
                seed=seed,
            )[0]
            reverse = distances(ref, q)
            for key, val in [
                ("visible", d[s].mean()),
                ("hidden", d[~s].mean()),
                ("p95", np.percentile(d[~s], 95)),
                ("reverse", reverse.mean()),
                ("symmetric", (d.mean() + reverse.mean()) / 2),
            ]:
                row[ver + "_" + key] = round(float(val), 6)
            for key in ("iou", "depth_mae", "normal_deg"):
                row[ver + "_" + key] = round(
                    float(
                        np.mean(
                            [
                                x[key]
                                for x in views
                                if x["version"] == ver and x["group"] == "novel"
                            ]
                        )
                    ),
                    6,
                )
        rows.append(row)
    print(
        tag,
        info.get("centers"),
        identical,
        ratio,
        [(x["old_hidden"], x["new_hidden"], x["disagree"]) for x in rows],
        flush=True,
    )
    return rows, views


def save(rows, file):
    with open(dst / file, "w") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    rows = []
    views = []
    for t in sys.argv[1:]:
        r, w = compare(t)
        rows += r
        views += w
        save(rows, "distance.csv")
        save(views, "views.csv")
