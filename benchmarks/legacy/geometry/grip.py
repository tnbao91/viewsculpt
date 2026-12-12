"""Fit a planar swept tube to a side attachment and check against five images."""

import numpy as np
from scipy.optimize import least_squares

from ..mesh import Mesh
from .deep import body


class OutlineMismatch(ValueError):
    """The observed contours do not support this tube."""


def field(p, params):
    # In the vertical plane use a rounded U, then sweep a circular section.
    angle, offset, end, height, straight, bend, width = params[:7]
    x, y, z = p.T
    u = x * np.cos(angle) + z * np.sin(angle) - end
    w = z * np.cos(angle) - x * np.sin(angle) - offset
    v = abs(y - height) - straight
    t = (
        np.hypot(np.maximum(u, 0), np.maximum(v, 0))
        + np.minimum(np.maximum(u, v), 0)
        - bend
    )
    if len(params) >= 8:
        width = width + params[7] * np.clip((y - height) / (straight + bend), -1.5, 1.5)
    if len(params) == 10:
        width += params[8] * np.exp(-(((u + end - params[9]) / params[6]) ** 2))
    return np.hypot(t, w) - width


def fit(m, vs, *, taper=False):
    n = len(vs[0].mask)
    mid = (n - 1) / 2
    cx, cy, r = body(vs)
    origin = np.array([cx - mid, 0, cy - mid])
    p = m.vertices * (n / 2) - origin
    rho = np.hypot(p[:, 0], p[:, 2])
    points = p[rho > r + (max(5.0, 0.14 * r) if taper else 3)]
    if len(points) < 300:
        raise ValueError("Too few attachment samples")
    x, y, z = points.T
    angle = np.arctan2(z.mean(), x.mean())
    w = np.percentile(abs(z * np.cos(angle) - x * np.sin(angle)), 90)
    h = (y.max() + y.min()) / 2
    tall = np.ptp(y) / 2 - w
    span = (x * np.cos(angle) + z * np.sin(angle)).max() - r - w
    if not 2 < w < 0.36 * r or min(tall, span) < 1.8 * w:
        raise ValueError("Short tube")
    opts = []
    for fraction in (0.25, 0.95):
        bend = fraction * min(span, tall)
        start = [angle, 0, r + span - bend, h, tall - bend, bend, w]
        if taper:
            start.extend([0.0, 0.0, r])
        result = least_squares(
            lambda a: field(points, a),
            start,
            loss="soft_l1",
            f_scale=0.45,
            bounds=(
                [angle - 0.2, -w, r - w * 2, h - w, 0, 0.4 * w, 0.55 * w]
                + ([-0.38 * w, -0.25 * w, r - 1e-6] if taper else []),
                [angle + 0.2, w, r + span, h + w, tall * 1.2, tall * 1.25, 1.45 * w]
                + ([0.38 * w, 0.6 * w, r + 1e-6] if taper else []),
            ),
            max_nfev=45,
        )
        opts.append(result)
    best = min(opts, key=lambda a: a.cost)
    return (
        p,
        rho,
        r,
        align(vs, origin, r, best.x),
        np.percentile(abs(best.fun), [50, 90, 99]),
    )


def proposal(m, vs):
    p, rho, r, a, errors = fit(m, vs)
    if errors[1] > 1.25 or errors[2] > 2.2 or a[5] < 0.8 * a[6]:
        raise ValueError("Poor tube fit")
    idx = (rho > r + 0.65) & (p[:, 0] * np.cos(a[0]) + p[:, 2] * np.sin(a[0]) > r - 2)
    q = p[idx]
    if len(q) < 300:
        raise ValueError("Missing side attachment")
    grad = np.column_stack(
        [(field(q + e, a) - field(q - e, a)) / 0.002 for e in np.eye(3) * 0.001]
    )
    delta = grad * (field(q, a) * np.clip((rho[idx] - r - 0.65) / 3.5, 0, 1))[:, None]
    v = m.vertices.copy()
    v[idx] -= delta * 2 / len(vs[0].mask)
    length = np.linalg.norm(delta, axis=1)
    if np.percentile(length, 90) > 1.4 or length.max() > a[-1]:
        raise ValueError("Excessive correction")
    from ..mesh.surface import guard

    for _ in range(3):
        v = preserve(m.vertices, v, m.faces, idx)
        v, report = guard(m.vertices, v, m.faces)
        if not report["changed"]:
            break
    return Mesh(v, m.faces), a, errors


def align(vs, origin, r, a):
    from scipy import ndimage as nd

    mid = (len(vs[0].mask) - 1) / 2
    # Opposite orthographic cameras share a silhouette. Check all five after fitting.
    rays = []
    signs = []
    for view in vs:
        if view.name in ("back", "right"):
            continue
        mask = view.mask
        edge = nd.binary_dilation(mask, iterations=2) ^ nd.binary_erosion(
            mask, iterations=2
        )
        y, x = np.where(edge)
        base = np.c_[x - mid, mid - y, np.zeros(len(x))] @ view.R - origin
        outside = (
            np.linalg.norm(base @ view.R[:2].T, axis=1)
            if view.name == "top"
            else abs(base @ view.R[0])
        )
        ok = outside > r + (0.28 if len(a) > 7 else 2.5)
        if ok.sum() > 1500:
            raise ValueError("Outline too complex")
        rays.append(
            (base[ok, None, :] + np.arange(-mid, mid + 1)[None, :, None] * view.R[2])
        )
        signs.append(np.where(mask[y[ok], x[ok]], 1.0, -1.0))
    signs = np.concatenate(signs)
    if len(signs) < 140:
        raise ValueError("Insufficient exposed edges")
    rays = np.vstack(rays)

    def update(q):
        u = rays[:, :, 0] * np.cos(q[0]) + rays[:, :, 2] * np.sin(q[0])
        d = field(rays.reshape(-1, 3), q).reshape(u.shape)
        d[u < r - 1] = np.inf
        j = np.argmin(d, axis=1)
        return rays[np.arange(len(j)), j], d.min(1)

    # Alternate closest ray samples with a margin loss for foreground and background.
    for _ in range(6):
        points, d = update(a)
        ok = abs(d) < 3
        if ok.sum() < 140 if len(a) > 7 else ok.mean() < 0.85:
            raise OutlineMismatch("Unexplained outline")

        def loss(q):
            s = field(points[ok], q) * signs[ok]
            return np.r_[np.maximum(s + 0.055, 0), 0.3 * (q - a)]

        limit = np.array([0.03, 1, 1, 1, 1, 1, 0.6])
        lower = [-np.inf] * 4 + [0, 1, 1]
        if len(a) > 7:
            limit = np.r_[limit, 0.7, 1.0, 1e-7]
            lower.extend([-np.inf, -np.inf, 0])
        a = least_squares(
            loss,
            a,
            bounds=(np.maximum(a - limit, lower), a + limit),
            max_nfev=25,
        ).x
    return a


def preserve(v, target, faces, move):
    """Project each threatened face back toward its initial signed area."""
    f = faces[move[faces].any(1)]
    a, b, c = v[f.T]
    N = np.cross(b - a, c - a)
    bound = 0.22 * (N * N).sum(1)
    x = target.copy()
    for _ in range(32):
        a, b, c = x[f.T]
        gap = bound - (N * np.cross(b - a, c - a)).sum(1)
        bad = gap > 0
        if not bad.any():
            break
        ids = f[bad]
        a, b, c = x[ids.T]
        grad = np.cross(np.stack([b - c, c - a, a - b], axis=1), N[bad, None])
        grad *= move[ids, None]
        step = 1.1 * gap[bad] / np.maximum((grad * grad).sum((1, 2)), 1e-25)
        nodes, inv, count = np.unique(
            ids.ravel(), return_inverse=True, return_counts=True
        )
        update = (grad * step[:, None, None]).reshape(-1, 3)
        x[nodes] += np.column_stack([np.bincount(inv, col) / count for col in update.T])
    return x


def refine(m, vs):
    import trimesh

    from ..fusion.clay import measure

    if m.colors is not None:
        raise ValueError("Repair before painting")
    if 2 * len(m.vertices) != len(m.faces):
        raise ValueError("Expected a single loop")
    b, a, e = proposal(m, vs)
    mesh = trimesh.Trimesh(b.vertices, b.faces, process=False)
    if not mesh.is_volume or mesh.body_count != 1:
        raise ValueError("Invalid tube")

    def normal(obj):
        x, y, z = obj.vertices[obj.faces.T]
        return np.cross(y - x, z - x)

    no = normal(m)
    if np.any((no * normal(b)).sum(1) < 0.15 * (no * no).sum(1)):
        raise ValueError("Unstable triangle")

    def errors(obj):
        return np.array(
            [
                (v.mask ^ np.isfinite(obj.render(v.name, len(v.mask))[0])).sum()
                for v in vs
            ]
        )

    old, new = errors(m), errors(b)
    if new.sum() > old.sum() or np.any(new - old > 3):
        raise ValueError("Silhouette loss")
    before, after = measure(m, vs), measure(b, vs)
    if after >= 0.97 * before:
        raise ValueError("Insufficient image gain")
    return b, dict(
        selected=True,
        photo_before=before,
        photo_after=after,
        mask_before=old.tolist(),
        mask_after=new.tolist(),
        tube_radius=float(a[-1]),
        parameters=a.tolist(),
        p90=float(e[1]),
    )
