"""Recover a radial height field by integrating normal slopes from ring shading."""

import numpy as np
from scipy import ndimage as nd

from ..fusion.clay_math import pooled_light
from ..mesh import Mesh
from .basin import outline


def calibrate(views, *, trim=False):
    top, rho, cx, cy, center, rim, outer = outline(views, trim=trim)
    data = []
    for v in views:
        if v.name == "top":
            continue
        mid = (len(v.mask) - 1) / 2
        offset = {"left": cy, "right": 2 * mid - cy, "front": cx, "back": 2 * mid - cx}[
            v.name
        ]
        j, i = np.where(v.mask)
        x = (i - offset) / outer
        y = (mid - j - center) / outer
        ok = (x * x + y * y < 0.97) & (j > j.min() + 3) & (y > -0.85)
        normals = np.stack([x[ok], y[ok], np.sqrt(1 - x[ok] ** 2 - y[ok] ** 2)], axis=1)
        data.append((normals, v.rgb[j[ok], i[ok]].mean(1)))
    lit, dark = pooled_light(data)
    if lit[2] < 20 or np.linalg.norm(lit[:2]) < 20:
        raise ValueError("Weak directional lighting")
    return top, cx, cy, outer, rim, lit, dark


def trace(gray, cx, cy, outer, lit, dark, *, max_depth=None):
    y, x = np.indices(gray.shape)
    rad = np.hypot(x - cx, y - cy)
    angles = np.linspace(0, 1.49, 300)
    rows = []
    for k in np.arange(1, 0.95 * outer, 0.5):
        ok = abs(rad - k) < 0.45
        if ok.sum() < 3:
            continue
        u = np.column_stack([(cx - x[ok]) / rad[ok], (y[ok] - cy) / rad[ok]])

        def predict(L):
            return (u @ L[:2])[:, None] * np.sin(angles) + L[2] * np.cos(angles) + L[3]

        err = abs(np.maximum(predict(lit), predict(dark)) - gray[ok, None])
        loss = np.minimum(14, err).mean(0)
        i = np.argmin(loss)
        rows.append([k, np.tan(angles[i]), loss[i], loss[0]])
    rad, slope, loss, flat = np.array(rows).T
    active = (slope > 0.32) & (flat > 6)
    if active.sum() < 0.35 * outer or loss[active].mean() > 2.4 or np.mean(loss) > 1.8:
        raise ValueError("Insufficient coherent wall shading")
    if np.median(slope[-4:]) > 0.15 or np.median(slope[:6]) > 0.15:
        raise ValueError("Cannot anchor wall at rim and floor")
    # Integrate inward from a level rim. Use subpixel radial samples.
    z = np.zeros_like(rad)
    z[:-1] = -np.cumsum((0.5 * (slope[1:] + slope[:-1]) * np.diff(rad))[::-1])[::-1]
    if max_depth is None:
        max_depth = 1.05 * outer
    if not 0.22 * outer < -z[0] < max_depth:
        raise ValueError("Implausible cavity depth")
    return rad, z, float(loss.mean())


def recover(m, views):
    trimmed = False
    try:
        top, cx, cy, outer, rim, lit, dark = calibrate(views)
    except ValueError:
        try:
            top, cx, cy, outer, rim, lit, dark = cylinder(views)
        except ValueError as original:
            try:
                top, cx, cy, outer, rim, lit, dark = calibrate(views, trim=True)
                trimmed = True
            except ValueError:
                raise original from None
    gray = top.rgb.mean(2)
    cx, cy = center_of_opening(gray, cx, cy, outer)
    rad, z, loss = trace(gray, cx, cy, outer, lit, dark)
    n = len(gray)
    mid = (n - 1) * 0.5
    d = m.render("top", n)[0]
    y, x = np.indices(gray.shape)
    r = np.hypot(x - cx, y - cy)
    interior = r < outer * 0.3
    deficit = np.median(d[interior] - (rim + np.interp(r[interior], rad, z)))
    if (
        not 0.025 * outer < abs(deficit) < 0.55 * outer
        or rim - np.median(d[interior]) < 0.14 * outer
    ):
        raise ValueError("No confirmed cavity depth error")
    v = m.vertices * n / 2
    x, h, t = v.T
    r = np.hypot(x + mid - cx, t + mid - cy)
    target = rim + np.interp(r, rad, z)
    visible = nd.map_coordinates(
        np.where(np.isfinite(d), d, -n), [t + mid, x + mid], order=1
    )
    delta = (
        (h - target)
        * np.clip((rim - h - 0.4) / 2, 0, 1)
        * np.clip((z[-1] - np.interp(r, rad, z)) / 0.8, 0, 1)
    )
    delta *= np.clip((h - visible + 4) / 2, 0, 1)
    delta[r >= rad[-1]] = 0
    from ..fusion.clay_math import fragments
    from ..inputs.images import ROT

    for name in ("front", "left", "right", "back", "bottom"):
        ids, _, _ = fragments(v @ ROT[name].T, m.faces, n)
        delta[m.faces[ids[ids >= 0]]] = 0
    initial = delta.copy()
    delta = project(v, m.faces, delta)
    if np.max(abs(delta - initial), initial=0) > 0.75:
        # Retreat from folds where raising a wall would pull the rim upward.
        initial = np.maximum(initial, -np.maximum(0, (rim - target - 2) * 0.32))
        delta = project(v, m.faces, initial.copy())
        if np.max(abs(delta - initial), initial=0) > 0.75:
            raise ValueError("Large local repair")
    b = v.copy()
    b[:, 1] -= delta
    candidate = Mesh(b * 2 / n, m.faces, m.colors)

    def error(mesh):
        depth, normal = mesh.render("top", n)
        pred = np.maximum(normal @ lit[:3] + lit[3], normal @ dark[:3] + dark[3])
        mask = np.isfinite(depth) & (np.hypot(xx - cx, yy - cy) < 0.9 * outer)
        return float(np.minimum(20, abs(gray[mask] - pred[mask])).mean())

    yy, xx = np.indices(gray.shape)
    before, after = error(m), error(candidate)
    if not after < 0.90 * before:
        raise ValueError("No shading gain on the cavity")
    return candidate, dict(
        shading_before=before,
        shading_after=after,
        method="integrated",
        trimmed_outline=trimmed,
        depth=float(-z[0]),
        score=loss,
        max_shift=float(abs(delta).max()),
        cx=float(cx),
        cy=float(cy),
    )


def project(v, f, delta):
    """With X and Z fixed, signed projected triangle areas are linear in Y."""
    moving = delta != 0
    f = f[moving[f].any(1)]
    a, b, c = v[f.T]
    N = np.cross(b - a, c - a)
    scale = (N * N).sum(1)
    # Derivative of N dot ((b-a) cross (c-a)) w.r.t. each vertex height.
    G = np.cross(np.stack([b - c, c - a, a - b], axis=1), N[:, None])[:, :, 1]
    G *= moving[f]
    for _ in range(32):
        excess = (G * delta[f]).sum(1) - 0.70 * scale
        bad = excess > 1e-10
        if not bad.any():
            break
        g = G[bad]
        step = (excess[bad] / np.maximum(1e-18, (g * g).sum(1)))[:, None] * g
        idx = f[bad].ravel()
        nodes, inverse, count = np.unique(idx, return_inverse=True, return_counts=True)
        delta[nodes] -= np.bincount(inverse, step.ravel()) / count
    return delta


def cylinder(views, *, body=None):
    """Calibrate horizontal light components on a cylindrical outer wall."""
    by_name = {v.name: v for v in views}
    if set(by_name) != {"front", "back", "left", "right", "top"}:
        raise ValueError("Five views needed")
    top = by_name["top"]
    j, i = np.where(top.mask)
    if len(i) < 1600:
        raise ValueError("Small silhouette")
    cx, cy = i.mean(), j.mean()
    outer = np.sqrt(len(i) / np.pi)
    if body is not None:
        cx, cy, outer = body
    y, x = np.indices(top.mask.shape)
    rho = np.hypot(x - cx, y - cy)
    if body is None and ((rho < outer) ^ top.mask).sum() > 0.02 * len(i):
        raise ValueError("Irregular silhouette")
    mid = (len(y) - 1) / 2
    data = []
    heights = []
    for name, c in [
        ("front", cx),
        ("back", 2 * mid - cx),
        ("left", cy),
        ("right", 2 * mid - cy),
    ]:
        view = by_name[name]
        j, i = np.where(view.mask)
        if not len(i) or np.ptp(j) < 0.45 * outer:
            raise ValueError("Missing straight wall")
        heights.append(mid - j.min() + 0.5)
        ok = (j > j.min() + 3) & (j < j.max() - 3)
        if body is not None:
            # Only sample full-width rows near the lower end, away from the attachment.
            ok &= (j > j.max() - 0.15 * np.ptp(j)) & (abs(i - c) < outer)
            if ok.sum() < 3 * outer:
                raise ValueError("Short base")
        u = (i[ok] - c) / outer
        if np.mean(abs(u) > 1.03) > 0.01 or not 0.97 < np.percentile(abs(u), 99) < 1.02:
            raise ValueError("Wall width mismatch")
        rows = view.mask[j.min() + 4 : j.max() - 3].sum(1)
        if body is None and np.max(abs(rows - 2 * outer)) > 2:
            raise ValueError("Wall is not cylindrical")
        keep = abs(u) < 0.96
        data.append((u[keep], view.rgb[j[ok][keep], i[ok][keep]].mean(1)))
    u, g = [np.concatenate(a) for a in zip(*data)]
    # Use the lit hemisphere and extrapolate the weakly lit side separately.
    A = np.column_stack([u, np.sqrt(1 - u * u), np.ones(len(u))])
    good = g > np.percentile(g, 12) + 4
    for _ in range(4):
        if good.mean() < 0.4:
            raise ValueError("Insufficient wall illumination")
        horizontal = np.linalg.lstsq(A[good], g[good], rcond=None)[0]
        good = abs(A @ horizontal - g) < 3
    gray = top.rgb.mean(2)
    # Estimate vertical light from Fourier coefficients on the brighter half
    # of each annulus. The ratio of coefficients cancels the unknown slope.
    estimates = []
    for k in np.arange(0.35 * outer, 0.9 * outer):
        mask = abs(rho - k) < 0.5
        D = np.column_stack(
            [
                (cx - x[mask]) / rho[mask],
                (y[mask] - cy) / rho[mask],
                np.ones(mask.sum()),
            ]
        )
        a = gray[mask]
        if np.ptp(a) < 24:
            continue
        ok = a > np.percentile(a, 35)
        coeff = np.linalg.lstsq(D[ok], a[ok], rcond=None)[0]
        if abs(coeff[0]) > 10 and coeff[0] * horizontal[0] > 0:
            estimates.append(horizontal[0] * coeff[1] / coeff[0])
    if len(estimates) < 5 or np.std(estimates) > 12:
        raise ValueError("Uncertain vertical light")
    lit = np.array([horizontal[0], np.median(estimates), horizontal[1], horizontal[2]])
    shadow = A @ horizontal < g - 3
    if shadow.sum() < 50:
        raise ValueError("Unconfirmed shadow")
    dark = np.r_[0.0, 0.0, np.linalg.lstsq(A[shadow, 1:], g[shadow], rcond=None)[0]]
    return top, cx, cy, outer, np.median(heights), lit, dark


def center_of_opening(gray, cx, cy, outer):
    """Fit a translated circular opening from distributed radial transitions."""
    a = np.linspace(0, 2 * np.pi, 160, endpoint=False)
    r = np.arange(0.32 * outer, 0.91 * outer, 0.25)
    x = cx + np.cos(a[:, None]) * r
    y = cy + np.sin(a[:, None]) * r
    samples = nd.map_coordinates(gray, [y, x], order=1)
    level = np.median(samples[:, -3:])
    active = abs(samples - level) > 12
    idx = np.where(active, np.arange(len(r)), -1).max(1)
    ok = (idx > 0) & (idx < len(r) - 2)
    if ok.mean() < 0.6:
        return cx, cy
    xx = x[ok, idx[ok]] - cx
    yy = y[ok, idx[ok]] - cy
    A = np.column_stack([2 * xx, 2 * yy, np.ones(len(xx))])
    keep = np.ones(len(xx), bool)
    for _ in range(4):
        if keep.mean() < 0.62:
            return cx, cy
        dx, dy, c = np.linalg.lstsq(A[keep], (xx * xx + yy * yy)[keep], rcond=None)[0]
        dist = np.hypot(xx - dx, yy - dy)
        keep = abs(dist - np.median(dist)) < 1.35
    if not 0.025 * outer < np.hypot(dx, dy) < 0.17 * outer:
        return cx, cy
    return cx + dx, cy + dy
