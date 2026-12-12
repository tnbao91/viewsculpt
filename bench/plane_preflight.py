"""Check whether a detected bevel explains a residual on a coarse flat face."""

import numpy as np
from body_build import verify
from lamp import lights
from lod_repair import fix
from paint_guard import inspect
from plane_cut import cut, propose
from warp_build import loss, masks, supported

from viewsculpt import Mesh


def recover(m, views, big, screen, expected):
    failed = [k for k, r in screen.items() if r["reason"]]
    if (
        len(failed) != 1
        or screen[failed[0]]["reason"] != "contrast on low-curvature surface"
    ):
        return None, []
    view = next(v for v in views if v.name == failed[0])
    lighting = lights(m, views)
    options = list(propose(m, view, lighting))
    if len(options) != 1:
        return None, []
    p = options[0]
    if p["slope"] or p["bevel"] < 3 or p["width"] * p["height"] < 350:
        return None, []
    record = []
    base = loss(m, views, lighting)
    before = masks(m, views)
    best = None
    score = (-np.inf, 0)
    for scale in (0.65, 0.85, 1.2, 1.8, 2.4):
        depth = p["bevel"] * scale
        row = {"depth": depth}
        record.append(row)
        try:
            candidate = cut(m, view, p, depth, grid=True)
            obj = fix(candidate, steps=3)[0]
            row["checks"] = verify(obj, expected)
            check = inspect(obj, big)
            gain = base - loss(obj, views, lighting)
            row.update(gain=gain.tolist(), screen=check)
            if any(x["reason"] for x in check.values()):
                continue
            if not supported(gain, before, masks(obj, views)):
                continue
            ranking = (-check[view.name]["outliers"], float(gain.sum()))
            if ranking > score:
                best = obj
                score = ranking
                winner = row
        except ValueError as e:
            row["reason"] = str(e)[:100]
    if best is not None:
        winner["selected"] = True
    return best, record


if __name__ == "__main__":
    from plane_probe import dest, names, prepare
    from transfer_clean import clean

    for tag in ("shallow", "deep"):
        folder = dest / tag
        m = clean(
            Mesh.load(folder / "base/start.glb"),
            prepare({k: folder / (k + ".png") for k in names}, 192, aligned=True),
        )[0]
        v, big = [
            prepare({k: folder / (k + ".png") for k in names}, n, aligned=True)
            for n in (192, 384)
        ]
        new, log = recover(m, v, big, inspect(m, big), 2)
        for row in log:
            print(
                tag,
                row["depth"],
                row.get("reason"),
                np.round(row.get("gain", [0])),
                row.get("screen", {}).get("front"),
                flush=True,
            )
