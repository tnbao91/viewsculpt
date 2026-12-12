"""Choose support carving by the total residual over calibrated camera images."""

import numpy as np
from edge_select import loss
from lamp import lights
from lod_repair import issues, validate
from part_build import blank, join


def alternatives(src, views, ps, extras):
    light = lights(src, views)
    before = loss(src, views, light)
    euler = validate(src)
    options = [("raw", src, float(before.sum()))]
    for name, scale, clearance in [
        ("union", 0, None),
        ("tight", 1.0, 0.68),
        ("medium", 1.12, 0.38),
        ("wide", 1.24, 0.18),
    ]:
        try:
            base = blank(src, ps, 192, scale, clearance) if scale else src
            m = join(base, [*ps, *extras], 192)
            validate(m, euler)
            if issues(m)[0].size:
                continue
            score = loss(m, views, light)
            options.append((name, m, float(score.sum())))
        except ValueError:
            continue
    from edge_exposure import select

    (which, m, value), coverage = select(options, views, light, ps, extras)
    return m, dict(
        chosen=which, coverage=coverage, errors={k: round(e, 2) for k, _, e in options}
    )


if __name__ == "__main__":
    import json

    from model_audit import OUT, names
    from transfer_build import dest, inputs, tags

    from viewsculpt import Mesh, prepare

    for tag in [*tags, "otter"]:
        if tag == "otter":
            folder = dest / "nested"
            src = Mesh.load(dest / "otter-edge.glb")
            images = {k: OUT / tag / (k + ".png") for k in names}
            data = folder / "parts/parts.json"
        else:
            folder = dest / tag
            src = Mesh.load(folder / "valid-edge.glb")
            images = inputs(tag)
            data = folder / "detail/parts/parts.json"
        record = json.loads(data.read_text())
        obj, log = alternatives(
            src,
            prepare(images, 192, aligned=True),
            np.array(record["parts"]),
            np.array(record["secondary"]),
        )
        print(tag, log, flush=True)
        obj.save(folder / "probe.glb")
        (folder / "probe.json").write_text(json.dumps(log, indent=2))
