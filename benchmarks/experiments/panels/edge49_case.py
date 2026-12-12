"""Replay archived image sets using the same 5 views at 192 px."""

import sys
from pathlib import Path

from model_audit import names

import viewsculpt
from viewsculpt import Mesh

root = Path(__file__).resolve().parents[3] / "audit"
out = root / "edge49"
dst = out / "release"
groups = {
    "plane": [
        "radio",
        "console",
        "keys",
        "raised",
        "pad",
        "deep",
        "mixed",
        "switches",
        "thin",
        "surface",
        "shallow",
    ],
    "organic": ["bunny", "cow", "bone"],
    "transfer": ["hare", "rook", "cub"],
}


def folder(tag):
    return root / next(g for g, ts in groups.items() if tag in ts) / tag


def model(tag):
    d = folder(tag)
    return Mesh.load(
        next(
            d / f
            for f in ["reference.glb", "truth.glb", "target.glb"]
            if (d / f).exists()
        )
    )


def images(tag):
    return {n: folder(tag) / f"{n}.png" for n in names}


def check():
    import os

    import research_maps as coreml

    class Miss(Exception):
        pass

    def reject(*args):
        raise Miss

    coreml._run_prediction = reject
    for g in groups.values():
        for tag in g:
            try:
                m = model(tag)
                vs = viewsculpt.prepare(images(tag), 192, aligned=True)
                count = 0
                for v in vs:
                    try:
                        coreml.predict(v, os.getenv("VIEWSCULPT_MODEL"))
                    except Miss:
                        continue
                    count += 1
                print(tag, count, len(m.faces), flush=True)
            except Exception as e:
                print(tag, e)


if __name__ == "__main__":
    if sys.argv[1] == "check":
        check()
    else:
        from edge49_batch import install

        install()
        assert "/curve48/final/isolate/" in viewsculpt.__file__
        for t in sys.argv[1:]:
            print(t, flush=True)
            result = viewsculpt.reconstruct(
                images(t), size=192, fusion="clay", aligned=True
            )
            result.save(out / f"{t}.glb")
            print(t, len(result.mesh.faces), flush=True)

tags = ["cow", "radio", "rook", "console", "bunny", "pad", "bone", "hare", "cub"]


def reference(tag):
    import trimesh

    mesh = model(tag)
    if tag not in groups["transfer"]:
        return mesh
    tm = trimesh.Trimesh(mesh.vertices, mesh.faces, process=False)
    obj = trimesh.boolean.union(tm.split(), engine="manifold")
    assert obj.is_volume and obj.body_count == 1
    return Mesh(obj.vertices, obj.faces)
