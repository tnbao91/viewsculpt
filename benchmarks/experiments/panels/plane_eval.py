import sys

from filter_trial import review
from lamp import lights, policy
from lamp_data import truth
from plane_fit import detect, planar
from plane_mirror import reflect
from plane_probe import dest, inputs, names
from plane_trial import flat
from relief_score import board
from transfer_review import samples
from warp_build import Mesh, fix, loss, masks, supported, verify
from warp_grid import refine

from audit import plot
from viewsculpt import prepare


def get(tag):
    if tag == "robot":
        m, v, lighting = inputs()
        return m, v, lighting, truth(tag)
    folder = dest / tag
    v = prepare({k: folder / (k + ".png") for k in names}, 192, aligned=True)
    m = Mesh.load(folder / "base/candidate.glb")
    return m, v, lights(m, v), Mesh.load(folder / "target.glb")


if __name__ == "__main__":
    tag = sys.argv[1]
    with policy(tag == "robot"):
        m, v, lighting, gt = get(tag)
        refs = dict(samples(gt))
        base = loss(m, v, lighting)
        before = masks(m, v)
        expected = verify(m, None)["euler"]
        models = {"Target": gt, "Prior": m}
        target, patches = detect(m, v, lighting)
        extra = [a for view in v if (a := reflect(m, view, lighting)) is not None]
        print(
            "prior",
            review(m, refs),
            flat(m, refs),
            "patches",
            len(patches),
            "extra",
            [a[2].sum() for a in extra],
            flush=True,
        )
        for name, strength, more in [
            ("hard", 30000, []),
            ("mirror", 30000, extra),
            ("light", 4000, extra),
        ]:
            for j, obj in enumerate(
                refine(
                    m,
                    v,
                    levels=(5, 2.5, 1.5),
                    steps=15,
                    rate=0.08,
                    edge=500,
                    tv=100,
                    constraint=planar(target, strength),
                    extra=more,
                )
            ):
                if j < 2:
                    continue
                key = tag + name + str(j)
                try:
                    p = dest / (key + ".glb")
                    fix(obj, steps=4)[0].save(p)
                    obj = Mesh.load(p)
                    verify(obj, expected)
                except ValueError as e:
                    print(key, str(e)[:52], flush=True)
                    continue
                gain = base - loss(obj, v, lighting)
                print(
                    key,
                    supported(gain, before, masks(obj, v)),
                    gain.round(),
                    review(obj, refs).round(5),
                    flat(obj, refs).round(3),
                    flush=True,
                )
                models[name] = obj
        if tag == "robot":
            board(models, dest / "mirror.png", (0, 41, 20), (0, 35, -52))
        plot("plane/" + tag + ".png", models, ["front", "back", 37, -52], errors=True)
