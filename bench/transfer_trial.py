"""Ablations fixed across all assets. No reference mesh used here."""

import sys

from body_mirror import detect
from inverse_refine import stages
from lod_repair import decimate, fix, issues, validate
from transfer_build import dest, inputs, tags

from viewsculpt import Mesh, prepare

cases = {
    "photo": {},
    "shared": dict(pooled=True, grazing=True),
    "edge": dict(pooled=True, grazing=True, edge_weight=550.0),
    "joint": dict(edge_weight=550.0),
}


def run(tag, methods):
    small = prepare(inputs(tag), 192, aligned=True)
    views = prepare(inputs(tag), 384, aligned=True)
    print(tag, detect(small), flush=True)
    base = Mesh.load(dest / tag / "weighted.glb")
    for name in methods:
        print(tag, name, flush=True)
        try:
            m = next(stages(base, views, **cases[name]))
            if len(m.faces) > 80000:
                m = fix(decimate(m, 80000))[0]
            path = dest / tag / (name + ".glb")
            m.save(path)
            obj = Mesh.load(path)
            print(
                tag, name, len(obj.faces), validate(obj, 2), issues(obj)[1], flush=True
            )
        except ValueError as e:
            print("failed", tag, name, str(e)[:240], flush=True)


if __name__ == "__main__":
    for tag in tags:
        run(tag, sys.argv[1:] or cases)
