from body_build import verify
from edge_select import loss
from filter_build import protect
from filter_join import stats
from filter_trial import review
from lamp import lights, policy
from lamp_data import truth
from relief_probe import inputs
from relief_score import board
from transfer_review import samples
from warp_grid import refine
from warp_trial import dest, folder, params

from viewsculpt import Mesh

if __name__ == "__main__":
    m = Mesh.load(folder / "candidate.glb")
    _, v, _ = inputs("otter", "drift", "candidate")
    gt = truth("otter")
    refs = dict(samples(gt))
    models = {"Target": gt, "Prior": m}
    with policy(True):
        light = lights(m, v)
        base = loss(m, v, light)
        fixed = protect(m, *params(folder)[2:])
        for name, opts in [
            ("deep", dict(fixed=fixed, levels=(8, 5, 3, 2, 1.4, 1.0), steps=25)),
            ("fine", dict(fixed=fixed, levels=(4, 2, 1), steps=22, rate=0.1)),
        ]:
            for i, obj in enumerate(refine(m, v, **opts)):
                key = name + str(i)
                path = dest / (key + ".glb")
                from lod_repair import fix

                try:
                    obj, hist = fix(obj, steps=4)
                except ValueError:
                    continue
                print(key, len(hist), flush=True)
                obj.save(path)
                obj = Mesh.load(path)
                try:
                    verify(obj)
                except ValueError as e:
                    print(key, str(e)[:50], flush=True)
                    continue
                gain = base - loss(obj, v, light)
                print(
                    key,
                    gain.round(),
                    round(gain.sum()),
                    review(obj, refs).round(5),
                    stats(obj),
                    flush=True,
                )
                models[name] = obj
    board(models, dest / "deep.png", (-5, 31, 44), (0, 38, -55))
