"""Audit exported objects at identical viewpoints, and count cross-section islands."""

import csv
import json
import sys

import numpy as np
from body_probe import grid
from limb_transfer import Mesh, dest, root, samples, truth, verify
from scipy import ndimage as nd
from topo_probe import names

from audit import plot
from viewsculpt.mesh import rotation
from viewsculpt.metrics import score


class Cameras:
    def __init__(self, m):
        self.m = m

    def render(self, key, n):
        if not isinstance(key, tuple):
            return self.m.render(key, n)
        yaw, pitch = key
        p = np.deg2rad(pitch)
        tilt = np.array(
            [[1, 0, 0], [0, np.cos(p), -np.sin(p)], [0, np.sin(p), np.cos(p)]]
        )
        return Mesh(self.m.vertices @ (tilt @ rotation(yaw)).T, self.m.faces).render(
            "front", n
        )


def count(a):
    return [int((np.bincount(nd.label(v)[0].ravel())[1:] > 3).sum()) for v in a]


def evaluate(tag, versions):
    m = truth(tag)
    refs = dict(samples(m))
    models = {"Reference": Cameras(m)}
    g = grid(m, 192, 0, 192)
    axis = {"horse": 2, "clean": 2, "roll": 1}.get(tag, 0)
    expected = count(np.moveaxis(g, axis, 0))
    path = root if tag.startswith("horse") else dest
    with (
        (dest / f"{tag}.csv").open("w") as f,
        (dest / f"{tag}-slices.csv").open("w") as s,
    ):
        w = csv.writer(f)
        sw = csv.writer(s)
        w.writerow(
            "version group angle miss extra iou depth normal detail_corr detail_mae".split()
        )
        sw.writerow("version row ref actual missing excess".split())
        for ver, name in versions:
            p = path / f"{ver}-{tag}.glb"
            if not p.exists():
                print(tag, name, "no export", flush=True)
                continue
            obj = Mesh.load(p)
            stats = verify(obj, None)
            models[name] = Cameras(obj)
            rows = []
            for k, pair in samples(obj):
                a, b = np.isfinite(refs[k][0]), np.isfinite(pair[0])
                q = score(refs[k], pair)
                x = [
                    q[key]
                    for key in [
                        "iou",
                        "depth_mae",
                        "normal_deg",
                        "detail_corr",
                        "detail_mae",
                    ]
                ]
                group = "input" if k in names else "novel"
                w.writerow([name, group, k, (a & ~b).sum(), (b & ~a).sum(), *x])
                if group == "novel":
                    rows.append(x)
            t = grid(obj, 192, 0, 192)
            actual = count(np.moveaxis(t, axis, 0))
            for i, (a, b) in enumerate(
                zip(np.moveaxis(g, axis, 0), np.moveaxis(t, axis, 0), strict=True)
            ):
                sw.writerow(
                    [name, i, expected[i], actual[i], (a & ~b).sum(), (b & ~a).sum()]
                )
            print(
                tag,
                name,
                json.loads(p.with_suffix(".json").read_text())["initialization"],
                stats,
                "mean",
                np.mean(rows, 0),
                "worst",
                min(r[0] for r in rows),
                "vol",
                np.sum(g & t) / np.sum(g | t),
                "missing",
                np.sum(g & ~t),
                "excess",
                np.sum(t & ~g),
                "slices",
                np.sum(np.array(actual) != expected),
                flush=True,
            )
    plot(f"limbs/release/{tag}.png", models, [(-72, -40), 37, 125, -135], True)
    plot(f"limbs/release/{tag}-masks.png", models, names, True)


if __name__ == "__main__":
    for tag in sys.argv[1:]:
        latest = (
            ("limbs", "audit.14") if tag.startswith("horse") else ("pairs", "audit.16")
        )
        evaluate(tag, [("join", "audit.13"), latest])
