"""Share a robust cross section along each straight stretch of the border."""

import numpy as np

from viewsculpt import Mesh


def align(m, v, p, strength=0.8):
    xyz = m.vertices @ v.R.T * 96
    x, y, z = xyz.T
    x = x + 95.5 - p["u"]
    y = y - 95.5 + p["v"]
    z = z - p["outer"] - p["slope"] * y
    for axis, a, b, w, h in [
        (0, x, y, p["width"], p["height"]),
        (1, y, x, p["height"], p["width"]),
    ]:
        for sign in [-1, 1]:
            d = a * sign - w
            margin = h - abs(b) - p["bevel"]
            ids = np.where((margin > 0) & (abs(d) < 4) & (abs(z) < 6))[0]
            if len(ids) < 24:
                continue
            t = d[ids] + z[ids]
            s = z[ids] - d[ids]
            out = s.copy()
            for start in range(0, len(t), 128):
                u = t[start : start + 128, None]
                dt = t[None, :] - u
                kernel = np.exp(-0.5 * (dt / 0.68) ** 2)
                fit = None
                for _ in range(2):
                    weight = (
                        kernel
                        if fit is None
                        else kernel / np.sqrt(1 + ((s - fit) / 0.18) ** 2)
                    )

                    def mean(q, weight=weight):
                        return (weight * q).sum(1, keepdims=True) / np.maximum(
                            1e-8, weight.sum(1, keepdims=True)
                        )

                    x0 = mean(dt)
                    y0 = mean(s)
                    slope = mean((dt - x0) * (s - y0)) / (mean((dt - x0) ** 2) + 0.005)
                    fit = y0 + slope * (dt - x0)
                out[start : start + len(u)] = (y0 - slope * x0).ravel()
            weight = (
                np.clip(margin[ids] / 4, 0, 1)
                * np.clip((4 - abs(d[ids])) / 2, 0, 1)
                * np.clip((6 - abs(z[ids])) / 2, 0, 1)
                * np.clip((0.7 - z[ids]) / 0.55, 0, 1)
            )
            delta = strength * weight * np.clip((out - s) * 0.5, -0.55, 0.55)
            xyz[ids, axis] -= sign * delta
            xyz[ids, 2] += delta * (1 - (p["slope"] * sign if axis else 0))
    return Mesh(xyz @ v.R / 96, m.faces)
