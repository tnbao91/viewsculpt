import csv
from pathlib import Path

import numpy as np
from axis62_holdout import cases, make
from general57 import Mesh, names

from viewsculpt.images import View
from viewsculpt.seams import split

root = Path("audit/cues63")
lights = [
    (-0.49, 0.65, 0.57),
    (0.49, 0.65, 0.57),
    (0.7, -0.25, 0.6),
    (-0.6, -0.4, 0.55),
    (0, 0.65, 0.75),
    (0.12, 0.8, 0.6),
]


def test(m, light):
    vs = []
    for k in names:
        z, n = m.render(k, 192)
        g = 61 + 169 * np.clip(n @ light, 0, 1) + 14 * n[:, :, 2]
        rgb = (g[:, :, None] * [0.86, 0.96, 1.0]).astype("uint8")
        vs.append(View(k, rgb, np.isfinite(z)))
    start = np.where(vs[0].mask[::-1].any(1))[0][0]
    end = np.where(vs[0].mask[::-1].any(1))[0][-1] + 1 - 20
    try:
        w, s, v = split(vs, start, end)
        return s, w, v
    except ValueError as exc:
        return 0, 0, str(exc)


if __name__ == "__main__":
    rows = []
    for yaw in [31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41]:
        cases["sweep"] = (4, yaw, 0, 53, 53, 6, 0.0)
        m = make("sweep")
        for sign in (1, -1):
            obj = (
                m
                if sign > 0
                else Mesh(m.vertices * [-1, 1, 1], m.faces[:, ::-1].copy())
            )
            out = []
            for light in lights:
                s, w, v = test(obj, light)
                out.append(s * sign)
                rows.append([yaw, sign, light, s, w, v])
            print(yaw, sign, np.int32(out), w, v, flush=True)
    with (root / "lighting.csv").open("w") as f:
        wr = csv.writer(f)
        wr.writerow(["yaw", "expected", "light", "predicted", "width", "evidence"])
        wr.writerows(rows)
