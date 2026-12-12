import sys

from rim import adjust, resample, smooth
from rim_trial import (
    Mesh,
    board,
    case,
    fix,
    lights,
    loss,
    masks,
    metrics,
    policy,
    root,
    supported,
    target,
    verify,
)


def probe(tag):
    path, vs, v, p = case(tag)
    m = Mesh.load(path)
    gt = target(tag)
    light = lights(m, vs)
    base = loss(m, vs, light)
    before = masks(m, vs)
    e = verify(m, None)["euler"]
    ref = gt.render(v.name, 768)
    print(tag, "prior", metrics(m, v, p, ref).round(3), flush=True)
    models = {"GT": gt, "prior": m}
    for size in (1.0, 1.25):
        r = resample(m, v, p, size)
        for steps in [2, 6]:
            for n in (12, 32):
                key = f"{size}-{steps}-{n}"
                try:
                    obj = fix(smooth(r, v, p, steps), steps=4)[0]
                    obj = fix(adjust(obj, vs, v, p, light, n), steps=4)[0]
                    f = root / f"{tag}-adj-{key}.glb"
                    obj.save(f)
                    obj = Mesh.load(f)
                    verify(obj, e)
                    gain = base - loss(obj, vs, light)
                    models[key] = obj
                    print(
                        tag,
                        key,
                        len(obj.faces),
                        metrics(obj, v, p, ref).round(3),
                        gain.round(1),
                        supported(gain, before, masks(obj, vs)),
                        flush=True,
                    )
                except ValueError as ex:
                    print(tag, key, str(ex)[:70], flush=True)
    board(tag + "-adj", models, v, p)


if __name__ == "__main__":
    for tag in sys.argv[1:]:
        with policy(tag == "robot"):
            probe(tag)
