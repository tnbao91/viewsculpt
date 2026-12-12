from pathlib import Path

import numpy as np
from sweep79_blind import fresh
from sweep79_fresh import new as extra
from sweep79_score import order
from sweep79_verify import new

from viewsculpt import Mesh, prepare
from viewsculpt.images import ROT
from viewsculpt.rim_depth import frames, inclined
from viewsculpt.round_profile import fit, solid

root = Path("audit/solid80")
old = root.parent / "sweep79"
tags = order + list(fresh) + list(new) + list(extra)


def views(p):
    return prepare(
        {k: p / (k + ".png") for k in ["front", "left", "back", "right", "top"]},
        192,
        aligned=True,
    )


def test(t):
    p = old / t
    for name, b, start, cut, width in frames(views(p), max_ratio=1):
        line = inclined(b, cut, width)
        if line is None:
            continue
        if np.nonzero(b[1].mask[:cut])[1].mean() > 96:
            continue
        x, e = fit(*b[:2], cut, line[1] - line[0])
        o = solid(x)
        m = Mesh(o.vertices @ ROT[name] / 96, o.faces)
        ref = Mesh.load(p / "truth.glb")

        def metric(view):
            z = ref.render(view, 192)[0][: cut - 2]
            y = m.render(view, 192)[0][: cut - 2]
            ok = np.isfinite(y) & np.isfinite(z)
            return [
                int((np.isfinite(y) ^ np.isfinite(z)).sum()),
                round(float(abs(y[ok] - z[ok]).mean()), 2),
            ]

        print(
            t,
            round(e, 2),
            np.round(2 * (x[3:6] + x[6]), 1),
            np.round(np.rad2deg(x[7:]), 1),
            round(x[6], 2),
            metric("front"),
            metric("back"),
        )
        break


if __name__ == "__main__":
    for t in tags:
        test(t)
