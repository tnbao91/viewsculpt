"""Screen geometry with input views. No reference geometry used."""

import numpy as np
from edge_select import loss
from inverse import calibrate
from lod_repair import issues, validate
from under_fair import solve
from under_solid import insert, warp


def accept(info, rows):
    if len(rows) != 6:
        return False
    if any(
        n < 40 or err is None or err > 4 or good < 0.62
        for name, i, n, err, good in rows
    ):
        return False
    if info["a"] * 2 > np.diff(info["x"])[0] + 1:
        return False
    if info["flat"] and info["height"] >= min(info["a"], info["b"]):
        return False
    return True


def trials(m, p, views, strong):
    if strong:
        yield "snap", lambda: warp(m, p, views, lift=0.52)
        yield "merge", lambda: insert(m, p, views)
        yield "recess", lambda: insert(m, p, views, shrink=1)
        yield "deep", lambda: insert(m, p, views, shrink=2)
    else:
        yield (
            "fair",
            lambda: solve(m, p, weight=0.0, strength=6.0, regularize=0.3, local=False),
        )
        yield (
            "mild",
            lambda: solve(m, p, weight=0.0, strength=2.0, regularize=0.5, local=True),
        )
        yield (
            "low",
            lambda: solve(m, p, weight=0.5, strength=6.0, regularize=0.5, extent=0.7),
        )


def stats(m, views, light):
    masks = []
    for v in views:
        hit = np.isfinite(m.render(v.name, 192)[0])
        masks.append(float((hit & v.mask).sum() / (hit | v.mask).sum()))
    return dict(masks=masks, loss=loss(m, views, light).tolist())


if __name__ == "__main__":
    import json

    from under_eval import bottom, cases, chart, dest, inputs, truth

    from viewsculpt import Mesh

    fits = json.loads((dest / "fits.json").read_text())
    data = {}
    models = {}
    for tag in cases:
        m, views = inputs(tag)
        light = calibrate(m, views, True)[0][-2:]
        record = fits[tag]
        p = record["profile"]
        strong = accept(p, record["support"])
        euler = validate(m)
        models[tag] = {"target": truth(tag), "prior": m}
        data[tag] = {}
        for key, fn in trials(m, p, views, strong):
            try:
                out = fn()
                path = dest / (tag + "-" + key + ".glb")
                out.save(path)
                out = Mesh.load(path)
                validate(out, euler)
                if issues(out)[0].size:
                    raise ValueError("Self-intersection")
                models[tag][key] = out
            except ValueError as e:
                print(tag, key, str(e)[:120], flush=True)
        for name, q in models[tag].items():
            if name == "target":
                continue
            scores = stats(q, views, light)
            r = bottom(q, models[tag]["target"])
            data[tag][name] = dict(**scores, **r)
            print(
                tag,
                name,
                round(sum(scores["loss"])),
                round(np.mean(scores["masks"]), 5),
                *(round(float(val), 3) for val in r.values()),
                flush=True,
            )
    (dest / "selections.json").write_text(json.dumps(data, indent=2))
    chart(models, "choices.png")
