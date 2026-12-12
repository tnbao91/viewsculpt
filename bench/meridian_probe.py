import numpy as np
from meridian_cases import pics, shape

from viewsculpt.basin import outline
from viewsculpt.clay_math import pooled_light
from viewsculpt.images import prepare


def side_light(views, cx, cy, center, outer):
    data = []
    for v in views:
        if v.name == "top":
            continue
        n = len(v.mask)
        mid = (n - 1) / 2
        offset = {"left": cy, "right": 2 * mid - cy, "front": cx, "back": 2 * mid - cx}[
            v.name
        ]
        j, i = np.where(v.mask)
        x = (i - offset) / outer
        y = (mid - j - center) / outer
        ok = (x * x + y * y < 0.97) & (j > j.min() + 3) & (y > -0.85)
        N = np.stack([x[ok], y[ok], np.sqrt(1 - x[ok] ** 2 - y[ok] ** 2)], axis=1)
        data.append((N, v.rgb[j[ok], i[ok]].mean(1)))
    return pooled_light(data)


def scan(top, cx, cy, outer, lit, dark):
    y, x = np.indices(top.mask.shape)
    rad = np.hypot(x - cx, y - cy)
    g = top.rgb.mean(2)
    angles = np.linspace(0, 1.49, 300)
    rows = []
    for k in np.arange(1, 0.95 * outer, 0.5):
        ok = abs(rad - k) < 0.45
        u = np.column_stack([(cx - x[ok]) / rad[ok], (y[ok] - cy) / rad[ok]])

        def predict(L):
            return (u @ L[:2])[:, None] * np.sin(angles) + L[2] * np.cos(angles) + L[3]

        err = abs(np.maximum(predict(lit), predict(dark)) - g[ok, None])
        loss = np.minimum(14, err).mean(0)
        i = np.argmin(loss)
        rows.append([k, np.tan(angles[i]), loss[i], loss[0]])
    return np.array(rows)


if __name__ == "__main__":
    for tag in ["flatbase", "taper", "curve", "drum", "offset", "vertical"]:
        o = shape(tag)
        vs = prepare(pics(o), 192, aligned=True)
        try:
            top, rho, cx, cy, c, h, r = outline(vs)
            lit, dark = side_light(vs, cx, cy, c, r)
        except ValueError:
            top = next(v for v in vs if v.name == "top")
            j, i = np.where(top.mask)
            cx, cy = i.mean(), j.mean()
            r = np.sqrt(len(i) / np.pi)
            lit = np.array([-58.4, 65.4, 91.0, 88.0])
            dark = np.array([0, 0, 18.0, 88.0])
        a = scan(top, cx, cy, r, lit, dark)
        print(tag, lit.round(1), dark.round(1), a[:, 1].sum() * 0.5)
        print(a[(a[:, 0] > 35) & (a[:, 0] < 56)][::2].round(2))
