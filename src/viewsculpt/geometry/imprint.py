"""Estimate signed local relief on a cylindrical wall from shading in side views."""

import numpy as np
from scipy import ndimage as nd
from scipy.optimize import least_squares

from ..fusion.sweep import illumination
from .deep import body


def profile(q, s, y):
    if len(q) == 7:
        u, h, w, length, p, angle, amp = q
        c, t = np.cos(angle), np.sin(angle)
        a, b = s - u, y - h
        f, g, k = profile((0, 0, w, length, p, amp), c * a - t * b, t * a + c * b)
        return f, c * g + t * k, c * k - t * g
    u, h, w, length, p, amp = q
    x = (s - u) / w
    z = (y - h) / length
    if p < 0:
        # Rounded elliptical cap, softened near its intersection with the wall.
        from scipy.special import expit

        t = 1 - x * x - z * z
        f = amp * np.logaddexp(0, -p * t) / (-p)
        grad = -2 * amp * expit(-p * t)
        return f, grad * x / w, grad * z / length
    f = amp * np.exp(-x * x - abs(z) ** p)
    return f, -2 * x * f / w, -p * np.sign(z) * abs(z) ** (p - 1) * f / length


def predict(q, x, y, r, lights):
    s = r * np.arcsin(x / r)
    for _ in range(6):
        dr = profile(q, s, y)[0]
        s = r * np.arcsin(np.clip(x / (r + dr), -0.998, 0.998))
    dr, g, h = profile(q, s, y)
    g *= r / (r + dr)
    c, t = np.cos(s / r), np.sin(s / r)
    scale = np.sqrt(1 + g * g + h * h)

    def shade(L):
        return ((t - c * g) * L[0] - h * L[1] + (c + t * g) * L[2]) / scale + L[3]

    return np.maximum(shade(lights[0]), shade(lights[1]))


def observations(m, vs, origin, r):
    for v in vs:
        if v.name == "top":
            continue
        n = len(v.mask)
        mid = (n - 1) / 2
        j, i = np.where(v.mask)
        gray = v.rgb.mean(2)
        x = i - mid - origin @ v.R[0]
        z = np.sqrt(np.maximum(0, r * r - x * x))
        d = m.render(v.name, n)[0]
        ok = (
            (abs(x) < 0.95 * r)
            & (j > j.min() + 5)
            & (j < j.max() - 5)
            & (abs(d[j, i] - origin @ v.R[2] - z) < 0.21 * r)
        )
        diff = np.zeros_like(gray)
        for col in np.unique(i[ok]):
            rows = j[ok & (i == col)]
            diff[rows, col] = gray[rows, col] - np.median(gray[rows, col])
        labels, num = nd.label(nd.binary_closing(abs(diff) > 7, iterations=2))
        for k in np.flatnonzero(np.bincount(labels.ravel())[1:] >= 135) + 1:
            mask = labels == k
            count = mask.sum()
            if count < 135:
                continue
            jj, ii = np.where(mask)
            if min(np.ptp(jj), np.ptp(ii)) < 6:
                continue
            use = ok & nd.binary_dilation(mask, iterations=3)[j, i]
            yield (
                count,
                v.name,
                v.R,
                x[use],
                mid - j[use],
                gray[j[use], i[use]],
                diff[j[use], i[use]],
            )


def solve(m, vs):
    cx, cy, r = body(vs, plain=True)
    mid = (len(vs[0].mask) - 1) / 2
    origin = np.array([cx - mid, 0, cy - mid])
    items = list(observations(m, vs, origin, r))
    item = max(items, key=lambda t: t[0], default=None)
    if item is None:
        raise ValueError("No localized relief")
    count, name, R, x, y, g, d = item
    lights = illumination(m, vs)[2]
    if len(m.faces) == 2 * len(m.vertices):
        from .grip import field, fit

        tube = fit(m, vs)[3]
        keep = field(np.c_[x, y, np.sqrt(r * r - x * x)] @ R, tube) > 1.2 * tube[-1]
        x, y, g, d = x[keep], y[keep], g[keep], d[keep]
    active = abs(d) > 7
    if active.sum() < 100:
        raise ValueError("Insufficient wall signal")
    s = r * np.arcsin(x[active] / r)
    u, h = np.mean(s), y[active].mean()
    w, length = np.ptp(s) / 3, np.ptp(y[active]) / 2.6

    def loss(q):
        return predict(q, x, y, r, lights) - g

    opts = []
    for sign in (-1, 1):
        for p, lo, hi in [(3, 1.5, 6), (-7, -20, -2)]:
            q = [u, h, w, length, p, sign * 0.08 * r]
            b = least_squares(
                loss,
                q,
                bounds=(
                    [u - w, h - length * 0.6, w * 0.4, length * 0.4, lo, -0.2 * r],
                    [u + w, h + length * 0.6, w * 2, length * 1.8, hi, 0.2 * r],
                ),
                loss="soft_l1",
                f_scale=4,
                max_nfev=35,
            )
            opts.append(b)
    best = min(opts, key=lambda t: t.cost)

    def joint(t):
        lit = lights[0].copy()
        lit[1] = t[-1]
        return np.r_[
            predict(t[:-1], x, y, r, (lit, lights[1])) - g, 0.4 * (t[-1] - lights[0][1])
        ]

    lo, hi = (-24, -2) if best.x[4] < 0 else (1.5, 6.5)
    refined = least_squares(
        joint,
        np.r_[best.x, lights[0][1]],
        bounds=(
            [
                u - w,
                h - length * 0.6,
                w * 0.4,
                length * 0.4,
                lo,
                -0.2 * r,
                lights[0][1] - 45,
            ],
            [
                u + w,
                h + length * 0.6,
                w * 2,
                length * 1.8,
                hi,
                0.2 * r,
                lights[0][1] + 45,
            ],
        ),
        loss="soft_l1",
        f_scale=3,
    )
    # Keep the simpler axis-aligned fit unless rotation explains a
    # substantial fraction of the residual, including the lighting prior.
    if np.mean(abs(refined.fun[:-1])) > 1:
        rotated = least_squares(
            joint,
            np.insert(refined.x, 5, 0.0),
            bounds=(
                [
                    u - w,
                    h - length * 0.6,
                    w * 0.3,
                    length * 0.3,
                    lo,
                    -np.pi / 2,
                    -0.2 * r,
                    lights[0][1] - 45,
                ],
                [
                    u + w,
                    h + length * 0.6,
                    w * 2,
                    length * 2,
                    hi,
                    np.pi / 2,
                    0.2 * r,
                    lights[0][1] + 45,
                ],
            ),
            loss="soft_l1",
            f_scale=3,
            max_nfev=45,
        )
        if rotated.cost < 0.8 * refined.cost and abs(rotated.x[5]) > 0.06:
            refined = rotated
    q = refined.x[:-1]
    lights[0][1] = refined.x[-1]
    err = float(np.mean(abs(refined.fun[:-1])))
    if not 1.5 < abs(q[-1]) < 0.19 * r or err > min(4, 0.35 * np.mean(abs(d))):
        raise ValueError("Uncertain signed profile")
    return origin, r, R, q, name, err, lights


def patch(m, vs, f, span=None):
    from scipy.sparse import coo_matrix
    from scipy.sparse.linalg import spsolve

    from ..mesh import Mesh
    from .grooves import boundary

    origin, r, R, q, name, e, lights = f
    n = len(vs[0].mask)
    v = m.vertices * n / 2 - origin
    x, y, z = (v @ R.T).T
    rho = np.hypot(x, z)
    s = r * np.arctan2(x, z)
    uv = np.c_[s, y]
    u, h, w, length, p = q[:5]
    sw = 2.4 * w if p > 0 else 1.55 * w
    sh = 1.3 * length if p > 0 else 1.55 * length

    if span is not None:
        sw, sh = span[0] * w, span[1] * length

    def extent(s, y):
        a, b = s - u, y - h
        if len(q) == 7:
            c, t = np.cos(q[5]), np.sin(q[5])
            a, b = c * a - t * b, t * a + c * b
        return np.maximum(abs(a) / sw, abs(b) / sh)

    cut = (extent(s, y) < 1) & (abs(rho - r) < 0.29 * r)
    if len(m.faces) == 2 * len(m.vertices):
        from .grip import field, fit

        tube = fit(m, vs)[3]
        cut &= field(v, tube) > 3

    faces = m.faces[cut[m.faces].any(1)]
    loop = boundary(faces)
    if abs(rho[loop] - r).max() > 0.12 * r:
        raise ValueError("Patch crosses a second surface")
    ii, jj = faces.ravel(), np.roll(faces, 1, axis=1).ravel()
    adj = coo_matrix((np.ones(len(ii)), (ii, jj)), shape=(len(v), len(v))).tocsr()
    from scipy.sparse.csgraph import laplacian

    L = laplacian(adj).tocsr()
    inner = np.setdiff1d(np.unique(faces), loop)
    if len(inner) < 80 or len(inner) > len(m.vertices) * 0.25:
        raise ValueError("Invalid wall patch")
    # Harmonic coordinates inside the observed boundary let folded interior
    # triangles spread out before we apply the signed radial height.
    uv[inner] = spsolve(L[inner][:, inner], -L[inner][:, loop] @ uv[loop])
    if (
        not np.isfinite(uv).all()
        or np.min(np.linalg.det(uv[faces[:, 1:]] - uv[faces[:, 0, None]])) <= 0
    ):
        raise ValueError("Folded wall coordinates")
    s, y = uv.T
    height = r + profile(q, s, y)[0]
    shift = spsolve(L[inner][:, inner], -L[inner][:, loop] @ (rho[loop] - height[loop]))
    height[inner] += shift * np.clip((extent(s[inner], y[inner]) - 0.25) / 0.75, 0, 1)
    out = m.vertices.copy()
    out[inner] = (
        ((np.c_[np.sin(s / r) * height, y, np.cos(s / r) * height][inner] @ R) + origin)
        * 2
        / n
    )
    out = out.astype("f").astype(float)
    if (
        not np.isfinite(out).all()
        or np.max(np.linalg.norm(out - m.vertices, axis=1)) * n / 2 > 0.25 * r
    ):
        raise ValueError("Unstable wall displacement")
    return Mesh(out, m.faces)


def refine(m, vs):

    if m.colors is not None:
        raise ValueError("Repair before painting")
    fit = solve(m, vs)
    q = fit[3]
    if len(q) == 6 and len(m.faces) != 2 * len(m.vertices):
        return evaluate(m, vs, fit)
    # Compare a compact footprint with larger ones that allow the
    # shoulders to decay smoothly. All candidates share the same fit.
    spans = [(2.4, 1.3), (1.6, 1.6), (2.4, 2.4)] if q[4] > 0 else [None]
    choices = []
    for span in spans:
        try:
            obj, info = evaluate(m, vs, fit, span)
        except ValueError as exc:
            reason = str(exc)
            continue
        info.update(span=span, angle_rad=float(q[5]) if len(q) == 7 else 0.0)
        choices.append((obj, info))
    if choices:
        obj, info = max(choices, key=lambda item: sum(item[1]["gains"].values()))
        if q[4] <= 0 or info["amplitude"] == 0:
            return obj, info
    else:
        if q[4] <= 0:
            raise ValueError(reason)
        obj = m
        info = dict(
            selected=True,
            view=fit[4],
            amplitude=float(q[-1]),
            fit_mae=fit[5],
            angle_rad=float(q[5]) if len(q) == 7 else 0.0,
            span=None,
        )
    from ..refinement.fairing import improve

    try:
        result, gains = improve(obj, vs, fit)
    except (ValueError, np.linalg.LinAlgError) as exc:
        if not choices:
            raise ValueError(f"{reason}, fairing: {exc}") from exc
        return obj, dict(info, fairing=False, fairing_reason=str(exc))
    total = {k: g + info.get("gains", {}).get(k, 0.0) for k, g in gains.items()}
    return result, dict(info, fairing=True, gains=total, fairing_gains=gains)


def evaluate(m, vs, fit, span=None):
    from ..mesh.surface import conflicts

    origin, r, R, q, name, err, (lit, dark) = fit
    b = patch(m, vs, fit, span)
    if len(conflicts(b.vertices, b.faces)[0]):
        raise ValueError("Patch self-intersection")

    def loss(mesh, v):
        d, p = mesh.render(v.name, len(v.mask))
        fg = np.isfinite(d)
        mask = fg ^ v.mask
        shade = np.maximum(p @ lit[:3] + lit[3], p @ dark[:3] + dark[3])
        error = np.where(
            fg & v.mask, np.minimum(abs(shade - v.rgb.mean(2)), 50), 50 * mask
        )
        return error, int(mask.sum())

    gains = {}
    for v in vs:
        before, x = loss(m, v)
        after, y = loss(b, v)
        if y > x:
            raise ValueError("Silhouette regression")
        gains[v.name] = float((before - after).sum())
    # Require another side to support the same geometry. A convincing
    # painted shadow in a single camera cannot establish relief.
    other = max(gain for key, gain in gains.items() if key not in (name, "top"))
    supported = other >= 60 and gains[name] >= 500
    if span is not None:
        supported = min(other, gains[name]) >= 30 and gains[name] + other >= 300
    if min(gains.values()) < -30 or not supported:
        if min(gains.values()) > -500:
            raise ValueError("Insufficient cross-view gain")
        # A secondary view must resolve the predicted feature and match a
        # smooth cylinder to within photometric noise. A hidden feature or
        # merely weak support does not justify removing existing geometry.
        flat = q.copy()
        flat[-1] = 0
        c = patch(m, vs, (*fit[:3], flat, *fit[4:]), span)
        support = []
        flat_gains = {}
        for v in vs:
            initial, x = loss(m, v)
            smooth, y = loss(c, v)
            if y > x:
                raise ValueError("Smooth silhouette regression")
            gain = float((initial - smooth).sum())
            flat_gains[v.name] = gain
            if v.name == name:
                continue
            if gain < -30:
                raise ValueError("Conflicting secondary geometry")
            relief, _ = loss(b, v)
            area = abs(relief - smooth) > 1
            if (
                v.name != "top"
                and area.sum() >= 80
                and gain > 500
                and smooth[area].mean() < 2
                and relief[area].mean() > 10
            ):
                support.append(v.name)
        if not support or len(conflicts(c.vertices, c.faces)[0]):
            raise ValueError("Insufficient cross-view gain")
        return c, dict(
            selected=True,
            view=name,
            amplitude=0.0,
            gains=flat_gains,
            smooth_support=support,
            relief_gains=gains,
        )
    return b, dict(
        selected=True, view=name, amplitude=float(q[-1]), fit_mae=err, gains=gains
    )
