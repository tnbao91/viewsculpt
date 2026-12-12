import numpy as np
from filter_trial import review
from lamp import policy
from lamp_data import truth
from plane_fit import detect, planar
from plane_probe import dest, inputs
from relief_score import board
from scipy import ndimage as nd
from transfer_review import samples
from warp_build import Mesh, fix, loss, masks, supported, verify
from warp_grid import refine


def flat(m, refs):
    rows = []
    for k, obs in samples(m):
        if k in ("front", "back", "left", "right", "top"):
            continue
        z, n = refs[k]
        d, p = obs
        # Camera-space flat areas have a nearly constant reference normal.
        delta = np.linalg.norm(
            np.stack(
                [
                    nd.maximum_filter(c, 3) - nd.minimum_filter(c, 3)
                    for c in n.transpose(2, 0, 1)
                ]
            ),
            axis=0,
        )
        ok = np.isfinite(z) & np.isfinite(d)
        err = np.degrees(np.arccos(np.clip((n * p).sum(2), -1, 1)))
        rows.append([err[ok & (delta < 0.01)].mean(), err[ok & (delta > 0.1)].mean()])
    return np.mean(rows, axis=0)


if __name__ == "__main__":
    m, v, lighting = inputs()
    gt = truth("robot")
    refs = dict(samples(gt))
    base = loss(m, v, lighting)
    before = masks(m, v)
    models = {"Target": gt, "Prior": m}
    print("prior", review(m, refs), flat(m, refs), flush=True)
    target, patches = detect(m, v, lighting)
    print("detected", len(patches), sum(len(x[0]) for x in patches), flush=True)
    with policy(True):
        for name, strength, tv in [
            ("control", 0, 100),
            ("soft", 4000, 100),
            ("hard", 30000, 100),
            ("extra", 15000, 350),
        ]:
            for j, obj in enumerate(
                refine(
                    m,
                    v,
                    levels=(5, 2.5, 1.5),
                    steps=15,
                    rate=0.08,
                    edge=500,
                    tv=tv,
                    constraint=planar(target, strength),
                )
            ):
                key = name + str(j)
                try:
                    p = dest / (key + ".glb")
                    fix(obj, steps=4)[0].save(p)
                    obj = Mesh.load(p)
                    verify(obj, verify(m, None)["euler"])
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
    board(models, dest / "faces.png", (0, 41, 20), (0, 35, -52))
