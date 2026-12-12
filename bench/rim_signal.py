import numpy as np


def signal(m, v, p, light, scale=4):
    n = 192 * scale
    z, g = m.render(v.name, n)
    y, x = np.ogrid[:n, :n]
    dx = abs((x + 0.5) / scale - 0.5 - p["u"]) - p["width"]
    dy = abs((y + 0.5) / scale - 0.5 - p["v"]) - p["height"]
    edge = abs(np.maximum(dx, dy)) < 3
    lum = np.maximum(*[g @ a[:3] + a[3] for a in light[v.name]])
    avg = lum.reshape(192, scale, 192, scale).mean((1, 3))
    select = edge.reshape(192, scale, 192, scale).any((1, 3)) & v.mask
    resid = abs(avg - v.rgb.mean(2))[select]
    noise = []
    for axis, a, b in [(0, dx, dy), (1, dy, dx)]:
        strip = (abs(a) < 2) & (b < -p["bevel"] - 2) & np.isfinite(z)
        delta = np.diff(g, n=2, axis=axis)
        ok = strip[1:-1] if axis == 0 else strip[:, 1:-1]
        noise.extend(np.linalg.norm(delta[ok], axis=1))
    if len(noise) < 16 or not len(resid):
        return np.zeros(4)
    return np.array(
        [
            resid.mean(),
            np.percentile(resid, 95),
            np.mean(noise),
            np.percentile(noise, 95),
        ]
    )


def waviness(m, v, p):
    # Parallel traces at constant distance from each straight rim.
    n = 768
    z = m.render(v.name, n)[0] / 4
    y, x = np.ogrid[:n, :n]
    dx = (x + 0.5) / 4 - 0.5 - p["u"]
    dy = (y + 0.5) / 4 - 0.5 - p["v"]
    z = z + p["slope"] * dy
    out = []
    for axis, a, b in [(0, dx, dy), (1, dy, dx)]:
        w, h = (p["width"], p["height"]) if axis == 0 else (p["height"], p["width"])
        for sign in [-1, 1]:
            rows, cols = np.where(
                (abs(sign * a - w) < 2) & (abs(b) < h - p["bevel"] - 2)
            )
            if not len(rows):
                continue
            arr = z[rows, cols].reshape(len(np.unique(rows)), -1)
            if not np.isfinite(arr).all():
                return None
            out.append(np.mean(abs(arr - np.median(arr, axis=axis, keepdims=True))))
    return float(np.mean(out)) if out else None
