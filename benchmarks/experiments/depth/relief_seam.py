"""Refine the junction of a new shell and the original surface with frozen central detail."""

import numpy as np
from body_mirror import ramp
from inverse import optimize
from lod_repair import fix

from viewsculpt import prepare


def settle(m, head, views):
    v = m.vertices * 96
    rel = (v - head[:3]) / head[3:]
    dist = np.linalg.norm(rel, axis=1)
    rim = ramp((0.45 - abs(dist - 1)) / 0.28)
    face = ramp((rel[:, 2] - 0.3) / 0.35)
    contact = ramp((abs(rel[:, 1]) - 0.35) / 0.38)
    w = rim * (1 - face) * contact
    return fix(
        optimize(
            m,
            views,
            steps=26,
            rate=0.12,
            pooled=True,
            tether=0.05,
            grazing=True,
            mobility=w,
            edge_weight=550.0,
        )
    )[0]


if __name__ == "__main__":
    import json

    from body_build import verify
    from edge_select import loss
    from lamp import policy
    from relief_build import diagnose
    from relief_extra import extra
    from relief_patch import compose
    from relief_probe import dest, inputs, names, root

    from viewsculpt import Mesh

    for mode in ["world", "drift"]:
        m, v, light = inputs("hare", mode, "candidate")
        data = json.loads(
            (dest / "verified" / mode / "hare/decision.json").read_text()
        )["attempts"][0]
        h = np.array(data["shell"])
        parts = list(np.array(data["parts"]))
        q = extra(h, parts, v, light)
        if q is not None:
            parts.append(q)
        out = compose(m, h, parts, [], margin=0.8, reach=0.6, clear=True)
        folder = root / mode / "hare"
        views = prepare({k: folder / (k + ".png") for k in names}, 384, aligned=True)
        cfg = json.loads(
            (
                folder / ("rotated" if mode == "world" else "auto") / "run.json"
            ).read_text()
        )["lighting"]
        with policy(True, cfg.get("world_axis")):
            for size, images in [(192, v)]:
                trial = settle(out, h, images)
                path = dest / f"{mode}-{size}.glb"
                trial.save(path)
                obj = Mesh.load(path)
                verify(obj, 2)
                gain = loss(m, v, light) - loss(obj, v, light)
                print(
                    mode,
                    size,
                    gain.round(1),
                    gain.sum(),
                    diagnose(obj, v, light, h),
                    flush=True,
                )
