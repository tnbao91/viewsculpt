from body_build import verify
from filter_trial import review
from lamp import policy
from model_audit import DIR, OUT, inputs, names
from transfer_review import samples
from warp_batch import cases, out, source
from warp_build import process, read
from warp_carve import estimate

from audit import plot
from viewsculpt import Mesh, prepare


def check(tag, obj, v):
    try:
        print("proposal", tag, estimate(obj, v), flush=True)
    except ValueError as e:
        print("skip", tag, str(e), flush=True)


if __name__ == "__main__":
    for case in cases:
        base, src, _, _ = source(case)
        info = read(src / "run.json")["lighting"]
        folder = out.parent / "regular" / case
        obj = Mesh.load(folder / read(folder / "decision.json")["selected"])
        with policy(info["separate"], info.get("world_axis")):
            check(
                case,
                obj,
                prepare({k: base / (k + ".png") for k in names}, 192, aligned=True),
            )
    for tag in ["panel", "bowl", "pot", "loop", "seal"]:
        folder = out.parent / "objects" / tag
        gt = Mesh.load(
            DIR / "pot-truth.glb" if tag == "pot" else OUT / tag / "truth.glb"
        )
        v = inputs(gt)
        prior = DIR.parent / "transfer" / (tag + "-edge.glb")
        m = Mesh.load(prior)
        chosen = process(
            prior,
            v,
            folder,
            folder / "regular",
            verify(m, None)["euler"],
            curvature=True,
        )
        obj = Mesh.load(chosen)
        refs = dict(samples(gt))
        print(tag, review(m, refs).round(5), review(obj, refs).round(5), flush=True)
        check(tag, obj, v)
        plot(
            f"warp/objects/{tag}/regular.png",
            {"Target": gt, "Prior": m, "Warp": obj},
            [*names, 37, -45],
            errors=True,
        )
