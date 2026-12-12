"""Refine ground-contact profiles with calibrated lighting across four views."""

import numpy as np
from lamp import at, lights
from scipy.optimize import minimize
from scipy.special import expit

from viewsculpt.images import unit


def refine(m, views, profile):
    light = lights(m, views)
    start = np.r_[
        profile["x"],
        profile["z"],
        profile["floor"],
        profile["a"],
        profile["b"],
        profile["height"],
    ]
    flat = profile["flat"]
    y, x = np.indices((192, 192))
    obs = []
    for view in views:
        name = view.name
        if name == "top":
            continue
        lat = name in ("left", "right")
        flip = name in ("back", "right")
        ref = m.render(name, 192)[0]
        for i in range(2):
            if lat and ((i == 1) != (name == "right")):
                continue
            k = 2 if lat else i
            u = 191 - x if flip else x
            sel = (
                (abs(u - start[k]) < start[5 if lat else 4] + 5)
                & (y > 95.5 + start[3] - min(24, start[6] + 9))
                & (y < 95.5 + start[3] + 2)
            )
            obs.append(
                (
                    name,
                    i,
                    k,
                    lat,
                    flip,
                    u[sel],
                    y[sel],
                    ref[sel],
                    view.rgb.mean(2)[sel],
                    view.mask[sel],
                )
            )

    def cost(q, details=False):
        a, b, h = q[4:]
        floor = q[3] + 95.5
        total = 0.18 * np.sum((q - start) ** 2) + 12 * (q[3] - start[3]) ** 2
        result = []
        for name, i, k, lat, flip, u, row, ref, obs_gray, mask in obs:
            r, s = (b, a) if lat else (a, b)
            origin = (
                (q[i] - 95.5) * (-1 if i == 0 else 1)
                if lat
                else (q[2] - 95.5) * (-1 if flip else 1)
            )
            X = (u - q[k]) * (-1 if flip else 1)
            Y = floor - h - row
            if flat:
                X = np.sign(X) * np.maximum(0, abs(X) - r + h)
                Y = np.minimum(0, Y)
                s0 = s - h
                r = s = h
            else:
                s0 = 0.0
            t = 1 - (X / r) ** 2 - (Y / h) ** 2
            Z = s * np.sqrt(np.maximum(1.0e-7, t))
            normal = unit(np.stack([X / r**2, Y / h**2, Z / s**2], 1))
            gray = np.maximum(*[normal @ g[:3] + g[3] for g in at(light, name)])
            diff = abs(gray - obs_gray)
            delta = origin + s0 + Z - ref
            vis = expit(90 * (t - 0.01)) * expit(2 * (delta + 1.8))
            if flat:
                vis *= expit(3 * (row - floor + h + 1))
            gain = np.where(mask, 1.8 / (1 + (diff / 8) ** 2) - 0.8, -2.0)
            total -= np.sum(vis * gain)
            if details:
                good = (vis > 0.55) & mask
                result.append(
                    (
                        name,
                        i,
                        int(good.sum()),
                        round(float(np.median(diff[good])), 2) if good.any() else None,
                        round(float(np.mean(diff[good] < 5)), 3) if good.any() else 0.0,
                    )
                )
        return result if details else total

    limit = np.r_[2.0, 2.0, 3.0, 0.65, 4.5, 6.0, 7.0]
    bounds = list(zip(np.maximum(start - limit, [0, 0, 0, 0, 5, 5, 2]), start + limit))
    out = minimize(
        cost,
        start,
        method="Powell",
        bounds=bounds,
        options={"xtol": 0.001, "maxiter": 12},
    )
    q = out.x
    info = dict(
        profile,
        x=q[:2].tolist(),
        z=float(q[2]),
        floor=float(q[3]),
        a=float(q[4]),
        b=float(q[5]),
        height=float(q[6]),
    )
    return info, cost(q, True)


if __name__ == "__main__":
    import json

    from under_eval import cases, dest, inputs
    from under_profile import fit

    data = {}
    for tag in cases:
        m, views = inputs(tag)
        p = fit(views)
        if p is None:
            continue
        q, quality = refine(m, views, p)
        data[tag] = dict(profile=q, support=quality)
        print(tag, q, quality, flush=True)
    (dest / "fits.json").write_text(json.dumps(data, indent=2))
