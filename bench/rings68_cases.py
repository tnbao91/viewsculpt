"""Paired input variations keep surfaces and change only the tessellation."""

import json
import runpy
import sys
from pathlib import Path

import edge49_case
import numpy as np
import trimesh
from general57 import names
from PIL import Image
from vessel67_blind import blind as fresh
from vessel67_cases import cases
from vessel67_cases import images as previous
from vessel67_extra import extra

import viewsculpt
from viewsculpt import Mesh

root = Path("audit/rings68")
known = ["cup", *cases, *extra, *fresh]
patterns = {
    "even": [[0.5], [0.5]],
    "thirds": [[1 / 3, 2 / 3]] * 2,
    "near-rim": [[0.1], [0.9]],
    "inner": [[0.5], []],
    "edge": [[0.04, 0.96]] * 2,
}
stress = {
    k + str(depth): (140, 24, 38, 5, depth, 104, (0.55, 0.44, 0.68), rings)
    for k, rings in patterns.items()
    for depth in [45, 123]
}


def images(t):
    return previous(t) if t in known else {k: root / t / (k + ".png") for k in names}


def build(t, params):
    h, b, a, w, d, s, light, breaks = params
    low, high = -h / 2, h / 2
    path = [
        (0, low),
        (b, low),
        (a, high),
        (a - w, high),
        (a - w - (a - b) * d / h, high - d),
        (0, high - d),
    ]
    for i, fractions in zip([3, 1], breaks):
        p, q = np.array(path[i : i + 2])
        path[i + 1 : i + 1] = [p + t * (q - p) for t in fractions]
    obj = trimesh.creation.revolve(np.array(path), sections=s)
    x, y, z = obj.vertices.T
    m = Mesh(np.c_[x, z, -y] / 96, obj.faces)
    p = root / t
    p.mkdir(exist_ok=True)
    m.save(p / "truth.glb")
    for name, out in images(t).items():
        z, g = m.render(name, 192)
        rgb = (57 + 160 * np.maximum(0, g @ light))[..., None] * [1, 0.85, 0.78]
        Image.fromarray(np.dstack([rgb, 255 * np.isfinite(z)]).astype("uint8")).save(
            out
        )


def generate(group):
    for t, p in group.items():
        build(t, p)
    edge49_case.images = images
    sys.argv[1:] = group.keys()
    runpy.run_module("edge49_batch", run_name="__main__")


if __name__ == "__main__":
    if sys.argv[1] == "build":
        generate(stress)
    else:
        import edge49_batch
        import general57_score as score

        edge49_batch.install()
        score.root = root
        print(viewsculpt.__file__, flush=True)
        mode = sys.argv[1]
        for t in sys.argv[2:] or stress:
            p = root / t
            p.mkdir(exist_ok=True)
            if t in known:
                for dest, src in [
                    ("truth.glb", "truth.glb"),
                    ("standard.glb", "final.glb"),
                    ("standard-score.csv", "final-score.csv"),
                ]:
                    if not (p / dest).exists():
                        (p / dest).symlink_to("../../vessel67/" + t + "/" + src)
            r = viewsculpt.reconstruct(images(t), aligned=True, size=192)
            print(t, r.report["multiview"].get("radial"), flush=True)
            r.save(p / (mode + ".glb"))
            (p / (mode + ".json")).write_text(
                json.dumps(r.report, default=str, indent=2)
            )
            score.audit(t, mode)
