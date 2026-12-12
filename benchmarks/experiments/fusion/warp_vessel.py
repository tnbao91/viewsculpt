"""Unseen procedural vessels with intentionally different base and wall thickness."""

import sys

import numpy as np
import trimesh
from body_build import verify
from clay_five import run
from filter_trial import review
from transfer_review import samples
from warp_build import read
from warp_objects import names, photo, root

from audit import plot
from viewsculpt import Mesh


def create(tag):
    floor, outer, inner, height, wall = (
        (17, 44, 32, 132, 7) if tag == "tall" else (7, 67, 51, 81, 11)
    )
    b = -height / 2
    h = -b
    profile = [
        [0, b],
        [inner + wall - 2, b],
        [inner + wall, b + 3],
        [outer, h - 2],
        [outer - 2, h],
        [outer - wall + 2, h],
        [outer - wall, h - 3],
        [inner, b + floor + 4],
        [inner - 4, b + floor],
        [0, b + floor],
    ]
    t = trimesh.creation.revolve(profile, sections=128)
    t.apply_transform(trimesh.transformations.rotation_matrix(-np.pi / 2, [1, 0, 0]))
    return Mesh((t.vertices + [6, 0, -4]) / 96, t.faces)


if __name__ == "__main__":
    tag = sys.argv[1]
    base = root / tag
    base.mkdir()
    gt = create(tag)
    gt.save(base / "truth.glb")
    for k in names:
        photo(*gt.render(k, 192)).save(base / (k + ".png"))
    build = base / "build"
    path = run(base, build, cpu=True, warp=True, cavity=True)
    print(read(build / "cavity/decision.json"))
    prior = next(
        x
        for x in read(build / "run.json")["options"]
        if x["accepted"] and not x["path"].startswith("cavity/")
    )
    models = {
        "Target": gt,
        "Prior": Mesh.load(build / prior["path"]),
        "Final": Mesh.load(path),
    }
    refs = dict(samples(gt))
    for k, m in models.items():
        z = m.render("top", 192)[0]
        print(
            k,
            round(np.max(z[np.isfinite(z)]) - z[91, 101], 2),
            verify(m, 2),
            review(m, refs).round(5),
        )
    plot(f"warp/objects/{tag}/masks.png", models, [*names, 37, -45], errors=True)
