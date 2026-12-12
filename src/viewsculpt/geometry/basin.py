"""Fit concentric spherical cavities from side outlines and upper-view shading."""

import numpy as np
from scipy import ndimage as nd

from ..fusion.clay_math import pooled_light
from ..mesh import Mesh


def outline(views, *, trim=False):
    side = {v.name: v for v in views}
    if set(side) != {"top", "front", "back", "left", "right"}:
        raise ValueError("Requires five orthographic views")
    top = side["top"]
    n = len(top.mask)
    y, x = np.where(top.mask)
    if len(y) < 1500:
        raise ValueError("Too few top pixels")
    cx, cy = x.mean(), y.mean()
    r = np.sqrt(len(y) / np.pi)
    j, i = np.indices(top.mask.shape)
    rho = np.hypot(i - cx, j - cy)
    if r < 24 or ((rho < r) ^ top.mask).sum() > 0.025 * len(y):
        raise ValueError("Noncircular outline")
    mid = (n - 1) / 2
    estimates = []
    arcs = []
    for key, center in [
        ("front", cx),
        ("back", 2 * mid - cx),
        ("left", cy),
        ("right", 2 * mid - cy),
    ]:
        rows, cols = np.where(side[key].mask)
        if not len(rows):
            raise ValueError("Missing side")
        h = mid - rows.min() + 0.5
        values = []
        for row in range(rows.min() + 2, rows.min() + int(0.62 * r)):
            col = cols[rows == row]
            if not len(col):
                continue
            values.extend(
                [
                    (mid - row, center - col.min() + 0.5),
                    (mid - row, col.max() - center + 0.5),
                ]
            )
        if len(values) < 18:
            raise ValueError("Short outer arc")
        a, b = np.array(values).T
        if trim:
            arcs.append((h, a, b))
            continue
        t, c = np.polyfit(a, a * a + b * b, 1)
        radius = np.sqrt(max(0, c + t * t / 4))
        error = np.abs(np.hypot(a - t / 2, b) - radius)
        if (
            abs(radius - r) > 0.06 * r
            or np.percentile(error, 90) > 0.85
            or not -0.08 * r < t / 2 - h < 0.42 * r
        ):
            raise ValueError("No matching outer curvature")
        estimates.append([t / 2, h, radius])
    if trim:
        center, rim, outer = consensus(arcs, r)
    else:
        center, rim, outer = np.median(estimates, axis=0)
    return top, rho, cx, cy, center, rim, outer


def consensus(arcs, r):
    """One median radius per height, so a unilateral protrusion has little leverage."""
    h = np.array([arc[0] for arc in arcs])
    if np.ptp(h) > 0 or any(not np.array_equal(a, arcs[0][1]) for _, a, _ in arcs):
        raise ValueError("Inconsistent rim or missing rows")
    rim = np.median(h)
    a = arcs[0][1][::2]
    edges = np.column_stack([b.reshape(-1, 2) for _, _, b in arcs])
    if np.any(edges <= 0):
        raise ValueError("Misaligned arcs")
    # Opposite cameras duplicate each edge. Two opposed bumps can move
    # half the observations. Only break a tie across disjoint inlier bands.
    lower, upper = np.sort(edges, axis=1)[:, 3:5].T
    mid = np.where(upper - lower > 1.8, lower, (lower + upper) / 2)
    k, c = np.polyfit(a, a * a + mid * mid, 1)
    center = k / 2
    radius = np.sqrt(max(0, c + center**2))
    dist = np.hypot(a[:, None] - center, edges) - radius
    good = abs(dist) <= 0.9
    if (
        abs(radius - r) > 0.06 * r
        or not -0.08 * r < center - rim < 0.42 * r
        or good.mean() < 0.82
        or good.sum(1).min() < 4
        or np.any(good.mean(0) < 0.50)
        or np.min(dist) < -1.4
        or np.max(dist) > 0.22 * r
        or np.max(dist) < 1.5
    ):
        raise ValueError("No isolated outward deviation")
    return center, rim, radius


def fit(top, rho, cx, cy, center, rim, outer):
    gray = top.rgb.mean(2)
    y, x = np.indices(gray.shape)
    # Locate the inner edge by the intensity trough as the wall steepens.
    radii = np.arange(0.52 * outer, 0.95 * outer, 0.5)
    med = np.array([np.median(gray[abs(rho - k) < 0.4]) for k in radii])
    edge = radii[med.argmin()]
    if edge > 0.9 * outer or med[-1] - med.min() < 25:
        raise ValueError("Weak rim contrast")
    mask = rho < edge - 0.75
    px, py, c = x[mask] - cx, cy - y[mask], gray[mask]
    best = None
    base = np.hypot(edge, center - rim)
    for R in np.arange(base - 0.35, base + 2.6, 0.15):
        N = np.column_stack((-px / R, -py / R, np.sqrt(1 - (rho[mask] / R) ** 2)))
        lit, dark = pooled_light([(N, c)])
        A = np.c_[N, np.ones(len(c))]
        for _ in range(4):
            err = abs(np.maximum(A @ lit, A @ dark) - c)
            ok = (A @ lit > A @ dark) & (err < 7)
            if ok.sum() < 0.32 * len(c):
                break
            lit = np.linalg.lstsq(A[ok], c[ok], rcond=None)[0]
        err = abs(np.maximum(A @ lit, A @ dark) - c)
        score = np.minimum(err, 7).mean()
        if best is None or score < best[0]:
            best = score, R, lit, dark
    score, R, lit, dark = best
    if score > 2.7 or lit[2] < 20 or np.linalg.norm(lit[:2]) < 20:
        raise ValueError("Poor spherical shading fit")
    return R, score, lit, dark


def recover(m, views):
    top, rho, cx, cy, center, rim, outer = outline(views)
    R, score, lit, dark = fit(top, rho, cx, cy, center, rim, outer)
    n = len(rho)
    mid = (n - 1) / 2
    depth, _ = m.render("top", n)
    rad = np.arange(0, R, 1.0)
    profile = np.array([np.median(depth[abs(rho - k) < 0.85]) for k in rad])
    if (
        not np.isfinite(profile).all()
        or not 0.25 * R < rim - profile[0] < 1.1 * R
        or np.median(np.diff(profile)) < 0.1
    ):
        raise ValueError("No existing open cavity")
    diff = profile - center + np.sqrt(np.maximum(0, R**2 - rad**2))
    diff = nd.gaussian_filter1d(diff, 1.2)
    if not 0.05 * R < np.median(diff[: len(diff) // 2]) < 0.52 * R:
        raise ValueError("Unconfirmed depth deficit")
    v = m.vertices * n / 2
    x, h, z = v.T
    r = np.hypot(x + mid - cx, z + mid - cy)
    # Only absorb small deviations supported by the shading model.
    yy, xx = np.indices(rho.shape)
    A = np.stack(
        [
            (cx - xx) / R,
            (yy - cy) / R,
            np.sqrt(np.maximum(0, 1 - (rho / R) ** 2)),
            np.ones_like(rho),
        ],
        axis=-1,
    )
    err = abs(np.maximum(A @ lit, A @ dark) - top.rgb.mean(2))
    support = (err < 7) & (rho < R - 1) & np.isfinite(depth)
    sigma = max(1.2, R * 0.025)
    blend = nd.map_coordinates(
        nd.gaussian_filter(support.astype(float), sigma), [z + mid, x + mid], order=1
    )
    delta = np.interp(r, rad, diff)
    offset = h - center + np.sqrt(np.maximum(0, R**2 - r**2))
    delta += blend * np.clip(offset - delta, -3, 3)
    opening = np.sqrt(max(0, R**2 - (center - rim) ** 2))
    delta *= np.clip((opening + 1.5 - r) / 4, 0, 1)
    # Move only the inner wall. Keep the exterior unchanged.
    inner = np.interp(r, rad, profile)
    exterior = center - np.sqrt(np.maximum(0, outer**2 - r**2))
    delta *= np.clip(
        ((h - exterior) / np.maximum(inner - exterior, 1) - 0.25) * 2, 0, 1
    )
    delta = np.maximum(0, delta) * np.clip((rim - h - 0.75) / 2.0, 0, 1)
    # Anchor every triangle sampled by a side camera or the underside.
    from ..fusion.clay_math import fragments
    from ..inputs.images import ROT

    for name in ("front", "left", "right", "back", "bottom"):
        ids, _, _ = fragments(v @ ROT[name].T, m.faces, n)
        delta[m.faces[ids[ids >= 0]]] = 0
    # Fade displacements into the pinned rim, including faces crossing
    # the visibility boundary between two pixel centers.
    i, j = m.faces.ravel(), np.roll(m.faces, -1, axis=1).ravel()
    weight = (delta > 0).astype(float)
    degree = np.maximum(1, np.bincount(i, minlength=len(v)))
    for _ in range(2):
        weight = np.minimum(
            weight, np.bincount(i, weight[j], minlength=len(v)) / degree
        )
    delta *= weight
    b = v.copy()
    b[:, 1] -= delta
    if np.max(delta, initial=0) < 1:
        raise ValueError("No movable cavity")
    return Mesh(b * 2 / n, m.faces, m.colors), dict(
        center=center,
        rim=rim,
        outer=outer,
        radius=R,
        score=score,
        max_shift=delta.max(),
    )


def checked(m, views):
    """Reject any topology risk or change to the exterior projections."""
    b, report = recover(m, views)
    return validate(m, views, b, report)


def solve(m, views):
    """Permit a non-spherical profile when a single radius is unsupported."""
    from .meridian import recover as integrate

    try:
        b, report = checked(m, views)
    except ValueError:
        b = None
    if b is not None and report["score"] <= 2.2:
        return b, report
    try:
        return validate(m, views, *integrate(m, views))
    except ValueError as original:
        from .shell import rebuild

        try:
            return rebuild(m, views)
        except ValueError:
            from .deep import recover as deep

            try:
                return deep(m, views)
            except ValueError:
                raise original from None


def validate(m, views, b, report):
    from ..mesh.surface import conflicts

    b = Mesh(b.vertices.astype("f").astype(float), b.faces, b.colors)

    def cross(v):
        p, q, r = v[m.faces.T]
        return np.cross(q - p, r - p)

    N = cross(m.vertices)
    if not np.isfinite(b.vertices).all() or np.any(
        (N * cross(b.vertices)).sum(1) < 0.25 * (N * N).sum(1)
    ):
        raise ValueError("Unstable wall orientation")
    bad, _ = conflicts(b.vertices, b.faces)
    if len(bad):
        raise ValueError("Wall self-intersection")
    n = len(views[0].mask)
    for name in ("front", "left", "back", "right", "bottom", "top"):
        before = m.render(name, n)[0]
        after = b.render(name, n)[0]
        fg = np.isfinite(before)
        if not np.array_equal(fg, np.isfinite(after)):
            raise ValueError("Changed silhouette")
        if name != "top" and np.max(abs(after[fg] - before[fg]), initial=0) > 0.05:
            raise ValueError("Exterior depth changed")
    return b, dict(selected=True, **report)
