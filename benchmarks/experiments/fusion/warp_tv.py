import sys

from body_build import verify
from filter_trial import review
from lamp import policy
from lamp_data import truth
from model_audit import OUT
from model_audit import inputs as photos
from relief_probe import inputs
from relief_score import board
from transfer_review import samples
from warp_batch import out, source
from warp_bend import energy
from warp_build import fix, lights, loss, masks, pins, supported
from warp_grid import refine

from viewsculpt import Mesh

if __name__ == "__main__":
    tag = sys.argv[1]
    if tag == "otter":
        _, src, rel, path = source("drift/otter")
        _, views, _ = inputs("otter", "drift", "candidate")
        gt = truth(tag)
        edge = 140
    else:
        src = rel = out.parent / "objects" / tag
        path = out.parent.parent / "transfer" / (tag + "-edge.glb")
        gt = Mesh.load(OUT / tag / "truth.glb")
        views = photos(gt)
        edge = 600
    m = Mesh.load(path)
    refs = dict(samples(gt))
    fixed = pins(m, src, rel)
    models = {"Target": gt, "Prior": m}
    before = masks(m, views)
    with policy(tag == "otter"):
        light = lights(m, views)
        base = loss(m, views, light)
        for tv in [100, 350, 800]:
            for j, obj in enumerate(
                refine(
                    m,
                    views,
                    levels=(8, 5, 3, 2),
                    steps=25,
                    edge=edge,
                    fixed=fixed,
                    tv=tv,
                )
            ):
                if j < 2:
                    continue
                key = f"{tag}-tv{tv}-{j}"
                try:
                    obj = fix(obj, steps=4)[0]
                    path = out.parent / (key + ".glb")
                    obj.save(path)
                    obj = Mesh.load(path)
                    verify(obj, None)
                except ValueError:
                    continue
                gain = base - loss(obj, views, light)
                print(
                    key,
                    supported(gain, before, masks(obj, views)),
                    round(gain.sum()),
                    review(obj, refs).round(5),
                    energy(obj).round(4),
                    flush=True,
                )
                models[str(tv)] = obj
    if tag == "otter":
        board(models, out.parent / "tv.png", (-5, 31, 44), (0, 38, -55))
