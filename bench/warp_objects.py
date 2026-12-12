"""Controls outside the character suite. Do not supply reference geometry to process."""

import sys

import numpy as np
import trimesh
from body_build import verify
from filter_trial import review
from model_audit import DIR, OUT, inputs, names, photo
from transfer_review import samples
from warp_batch import out
from warp_build import process

from audit import plot
from viewsculpt import Mesh

root = out.parent / "objects"


def mug():
    profile = np.array(
        [
            [0, -56],
            [39, -56],
            [43, -54],
            [46, -50],
            [50, 49],
            [49, 53],
            [46, 55],
            [43, 54],
            [42, 51],
            [38, -40],
            [35, -46],
            [0, -46],
        ]
    )
    cup = trimesh.creation.revolve(profile, sections=112)
    cup.apply_transform(trimesh.transformations.rotation_matrix(-np.pi / 2, [1, 0, 0]))
    handle = trimesh.creation.torus(
        major_radius=31, minor_radius=7, major_sections=96, minor_sections=32
    )
    handle.vertices *= np.array([0.88, 1.0, 1.0])
    handle.vertices += [44, 0, 0]
    # Keep the handle out of the cavity.
    handle = trimesh.boolean.intersection(
        [handle, trimesh.creation.box([70, 110, 50]).apply_translation([78, 0, 0])],
        engine="manifold",
    )
    shape = trimesh.boolean.union([cup, handle], engine="manifold")
    return Mesh((shape.vertices + [-14, 0, 0]) / 96, shape.faces)


def run(tag):
    dest = root / tag
    dest.mkdir(parents=True, exist_ok=False)
    if tag == "mug":
        from clay_five import run as reconstruct

        gt = mug()
        gt.save(dest / "truth.glb")
        for k in names:
            photo(*gt.render(k, 192)).save(dest / (k + ".png"))
        path = reconstruct(dest, dest / "build", auto_light=True, warp=True)
        import json

        options = json.loads((dest / "build/run.json").read_text())["options"]
        baseline = next(
            x for x in options if x["accepted"] and not x["path"].startswith("warp/")
        )
        prior = dest / "build" / baseline["path"]
    else:
        gt = Mesh.load(
            DIR / "pot-truth.glb" if tag == "pot" else OUT / tag / "truth.glb"
        )
        prior = out.parent.parent / "transfer" / (tag + "-edge.glb")
        expected = verify(Mesh.load(prior), None)["euler"]
        path = process(prior, inputs(gt), dest, dest / "warp", expected)
    models = {"Target": gt, "Prior": Mesh.load(prior), "Warp": Mesh.load(path)}
    refs = dict(samples(gt))
    print(tag, verify(models["Warp"], None), path.name, flush=True)
    for key in ["Prior", "Warp"]:
        print(key, review(models[key], refs).round(5), flush=True)
    plot(f"warp/objects/{tag}/masks.png", models, [*names, 37, -45], errors=True)


if __name__ == "__main__":
    for tag in sys.argv[1:]:
        try:
            run(tag)
        except Exception:
            import traceback

            traceback.print_exc()
