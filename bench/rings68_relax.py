"""Explore independent wall normal interpolation and competing interior depths."""

import json

import numpy as np
from rings68_cases import images, root
from scipy.optimize import least_squares

from viewsculpt import Mesh, prepare
from viewsculpt.revolution import profile
from viewsculpt.vessel import frustum, lathe


def probe(t):
    p = root / t
    initial = json.loads((p / "final.json").read_text())["multiview"]["radial"][
        "vessel"
    ]
    vs = prepare(images(t), 192, aligned=True)
    params = frustum(profile(vs)[1])
    lo, hi, b, a = params
    slope = (a - b) / (hi - lo)
    q = initial["depth"]
    width = initial["width"]
    span = slope * q - initial["shift"]
    outer = initial.get("outer", [])
    top = next(v for v in vs if v.name == "top")
    y, x = np.where(top.mask)
    hold = (x // 11 + 2 * (y // 11)) % 4 == 0
    target = top.rgb[y, x].mean(1)
    g = np.array(initial["light"])

    def model(v):
        d, w, r, i, j = v
        rings = (i,) if j < 0.02 else (i, i + (1 - i) * j)
        return lathe(params, w, d, 192, d * slope - r, outer=outer, inner=rings)

    def residual(v):
        m = model(v)
        n = m.render("top", 192)[1][y, x]
        return np.maximum(n @ g[:3] + g[3], initial["ambient"]) - target

    def fun(v):
        d, w, r, i, j = v
        return np.r_[residual(v)[~hold], 500 * max(0, d * slope - r - w + 0.75)]

    results = []
    for d in [q, hi - lo - 3, 0.55 * (hi - lo)]:
        for i, j in [(0.26, 0), (0.18, 0.75)]:
            start = [d, width, span, i, j]
            sol = least_squares(
                fun,
                start,
                bounds=(
                    [5, 1, 0.01, 0.02, 0],
                    [hi - lo - 1, a / 2, a * 0.7, 0.97, 0.98],
                ),
                diff_step=0.001,
                max_nfev=24,
                loss="soft_l1",
                f_scale=2,
            )
            err = np.abs(residual(sol.x))
            results.append((err[~hold].mean(), err[hold].mean(), sol.x))
    results.sort(key=lambda r: r[0])
    print(t, "train, validation, depth, width, radial span, ring params", flush=True)
    for train, val, v in results:
        print(np.round([train, val, *v], 3), flush=True)
    m = model(results[0][2])
    m.save(p / "relax.glb")
    z = Mesh.load(p / "relax.glb").render("top", 192)[0]
    print(t, "selected", round(z.max() - z[96, 96], 3), flush=True)


if __name__ == "__main__":
    for t in ["unequal", "rim-only", "band", "mixed"]:
        probe(t)
