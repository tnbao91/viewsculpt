"""Compare local geometry against all five inputs under a fixed light estimate."""

import numpy as np
from lamp import at, lights
from lod_repair import issues, validate
from part_build import blank, join
from scipy import ndimage as nd


def loss(mesh, views, light):
    errors = []
    for v in views:
        d, p = mesh.render(v.name, len(v.mask))
        valid = np.isfinite(d)
        inner = nd.binary_erosion(v.mask)
        pred = np.maximum(*[p @ g[:3] + g[3] for g in at(light, v.name)])
        diff = np.abs(pred - v.rgb.mean(2))
        errors.append(
            np.where(
                valid ^ v.mask,
                50.0,
                np.where(valid & inner, np.minimum(diff, 60.0), 0.0),
            ).sum()
        )
    return np.array(errors)


def choose(src, views, parts, extras=()):
    light = lights(src, views)
    before = loss(src, views, light)
    euler = validate(src)

    def trial(params):
        m = join(blank(src, params, 192, 1.24, 0.18), params, 192)
        validate(m, euler)
        if issues(m)[0].size:
            raise ValueError("collision")
        return m, loss(m, views, light)

    kept = []
    scores = []
    for p in parts:
        try:
            m, errors = trial([p])
            delta = before - errors
            scores.append(delta.tolist())
            if delta.sum() > 0 and delta[0] > 0:
                kept.append(p)
        except ValueError:
            scores.append(None)
    best = src
    current = before
    for ps in [kept, kept + list(extras)] if extras else [kept]:
        if not ps:
            continue
        try:
            m, errors = trial(ps)
            if errors.sum() < current.sum():
                best, current = m, errors
        except ValueError:
            continue
    return best, dict(
        before=before.tolist(),
        after=current.tolist(),
        individual=scores,
        retained=len(kept),
        changed=best is not src,
    )


if __name__ == "__main__":
    import json

    from transfer_build import dest, inputs, tags

    from viewsculpt import Mesh, prepare

    for tag in tags:
        folder = dest / tag
        views = prepare(inputs(tag), 192, aligned=True)
        src = Mesh.load(folder / "valid-edge.glb")
        data = json.loads((folder / "detail/parts/parts.json").read_text())
        m, row = choose(src, views, np.array(data["parts"]))
        print(tag, np.round(row["individual"]), row["changed"], flush=True)
        (folder / "selection.json").write_text(json.dumps(row, indent=2))
        m.save(folder / "selected.glb")
