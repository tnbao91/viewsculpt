"""Infer a paired near-ground cross section from orthogonal silhouette runs."""

import numpy as np
from body_mirror import spans
from scipy.optimize import least_squares


def fit(views):
    masks = {v.name: v.mask for v in views}
    if set(masks) != {"front", "back", "left", "right", "top"}:
        return None
    front, side = masks["front"], masks["left"]
    n = len(front)
    if n != 192 or any(not m.any() or m.shape != (n, n) for m in masks.values()):
        return None
    for a, b in [("front", "back"), ("left", "right")]:
        if (masks[a] ^ masks[b][:, ::-1]).sum() > 0.01 * masks[a].sum():
            return None
    y = max(np.where(front)[0])
    if y >= n - 2 or y < 20 or max(np.where(side)[0]) != y:
        return None
    cx = []
    cz = []
    widths = []
    for j in range(18):
        fx = spans(front[y - j])
        sz = spans(side[y - j])
        if len(fx) not in (1, 2) or len(sz) != 1:
            break
        if len(fx) == 2:
            centers = fx.mean(1) - 0.5
            if abs(np.ptp(np.diff(fx, axis=1))) > 3:
                break
            if cx and max(abs(centers - cx[0])) > 2:
                break
            cx.append(centers)
        if not cx:
            break
        z = sz.mean() - 0.5
        if cz and abs(z - cz[0]) > 3.6:
            break
        cz.append(z)
        a = (
            np.diff(fx, axis=1).mean() / 2
            if len(fx) == 2
            else (fx[0, 1] - fx[0, 0] - np.diff(np.median(cx, axis=0))[0]) / 2
        )
        b = (sz[0, 1] - sz[0, 0]) / 2
        if widths and min(a - widths[-1][0], b - widths[-1][1]) < -0.65:
            break
        widths.append([a, b])
    if len(widths) < 5 or len(cx) < 3:
        return None
    centers = np.median(cx, axis=0)
    center_z = np.median(cz)
    w = np.array(widths)
    depth = np.arange(len(w))
    flat = np.min(w[0] / w.max(0)) > 0.49
    bottom = np.median(w[-3:], axis=0)
    if bottom.min() < 7 or bottom.max() > 34:
        return None

    def residual(q):
        a, b, h, fraction = q
        d = np.clip((depth + fraction) / h, 0.0, 1.0)
        profile = np.sqrt(d * (2 - d))
        radius = np.array([a, b])
        if flat:
            model = radius - h * (1 - profile[:, None])
        else:
            model = radius * profile[:, None]
        return np.r_[(model - w).ravel(), (fraction - 0.5) * 0.45]

    x0 = np.r_[bottom, len(w) * 0.85, 0.5]
    lower = np.r_[bottom * 0.86, 2.0, 0.001]
    upper = np.r_[bottom * 1.32, 23.0, 0.999]
    q = least_squares(
        residual, x0, bounds=(lower, upper), loss="soft_l1", f_scale=0.35
    ).x
    a, b, h, frac = q
    error = np.sqrt(np.mean(residual(q) ** 2))
    if error > 0.85 or (flat and h >= min(a, b)) or 2 * a > np.diff(centers)[0] + 2:
        return None
    return dict(
        x=centers.tolist(),
        z=float(center_z),
        floor=float(y + frac - 95.5),
        a=float(a),
        b=float(b),
        height=float(h),
        flat=bool(flat),
        error=float(error),
        samples=len(w),
    )


def target(v, profile):
    x, d, z = v.T
    a, b, h = [profile[k] for k in ("a", "b", "height")]
    dx = np.min(np.abs(x[:, None] + 95.5 - np.array(profile["x"])), axis=1)
    dz = np.abs(z + 95.5 - profile["z"])
    if profile["flat"]:
        r2 = (np.maximum(0, dx - a + h) ** 2 + np.maximum(0, dz - b + h) ** 2) / h**2
    else:
        r2 = (dx / a) ** 2 + (dz / b) ** 2
    down = np.sqrt(np.maximum(0, 1 - r2))
    goal = profile["floor"] - h * (1 - down)
    return goal, down


if __name__ == "__main__":
    from under_eval import cases, inputs

    for tag in cases:
        m, views = inputs(tag)
        print(tag, fit(views))
