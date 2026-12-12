"""Estimate a bending tube from exposed surface and multi-view contours."""

import numpy as np
from scipy import ndimage as nd
from scipy.optimize import least_squares

from ..refinement.reattach import replace
from .deep import body


def basis(y):
    """Constant, linear and three harmonics over normalized handle height."""
    f = y[:, None] * np.arange(1, 4) * np.pi / 2
    return np.column_stack([np.ones(len(y)), y, np.cos(f), np.sin(f)])


def field(p, a):
    """Arc pose [angle, end, height, bend] then lateral and radius coefficients."""
    x, y, z = p.T
    angle, end, h, bend = a[:4]
    c, s = np.cos(angle), np.sin(angle)
    u = x * c + z * s - end
    w = z * c - x * s
    B = basis(np.clip((y - h) / bend, -1.7, 1.7))
    off = B @ a[4:12]
    width = B @ a[12:]
    return np.hypot(np.hypot(u, y - h) - bend, w - off) - width


def differential(p, a):
    x, y, z = p.T
    angle, end, h, bend = a[:4]
    c, s = np.cos(angle), np.sin(angle)
    u = x * c + z * s - end
    j = np.clip((y - h) / bend, -1.7, 1.7)
    f = j[:, None] * (np.pi / 2 * np.arange(1, 4))
    C, S = np.cos(f), np.sin(f)
    A = np.column_stack([np.ones(len(y)), j, C, S])
    D = (
        np.column_stack(
            [
                np.zeros(len(y)),
                np.ones(len(y)),
                -S * np.arange(1, 4) * np.pi / 2,
                C * np.arange(1, 4) * np.pi / 2,
            ]
        )
        / bend
    )
    D[abs(j) >= 1.7] = 0
    w = z * c - x * s - A @ a[4:12]
    d = np.maximum(np.hypot(u, y - h), 1e-5)
    ring = d - bend
    section = np.maximum(np.hypot(w, ring), 1e-5)
    lateral = w / section
    tangent = ring / (section * d)
    grad = np.c_[
        c * u * tangent - s * lateral,
        (y - h) * tangent - lateral * (D @ a[4:12]) - D @ a[12:],
        s * u * tangent + c * lateral,
    ]
    return section - A @ a[12:], grad


def observations(obj, vs, origin, r):
    from ..fusion.sweep import illumination

    samples = []
    n = len(vs[0].mask)
    mid = (n - 1) / 2
    for view in vs:
        depth, normal = obj.render(view.name, n)
        y, x = np.where(
            nd.binary_erosion(view.mask) & np.isfinite(depth) & (normal[:, :, 2] > 0.48)
        )
        pos = np.c_[x - mid, mid - y, depth[y, x]] @ view.R - origin
        use = np.hypot(pos[:, 0], pos[:, 2]) > r + 4
        pts = pos[use]
        samples.append(
            (
                pts,
                np.broadcast_to(view.R, (len(pts), 3, 3)),
                view.rgb[y[use], x[use]].mean(1),
            )
        )
    pts, R, gray = map(np.concatenate, zip(*samples))
    if len(pts) < 200:
        raise ValueError("Too few visible tube samples")
    pts, R, gray = [ar[:: max(1, len(pts) // 950)] for ar in (pts, R, gray)]
    lit, dark = illumination(obj, vs)[2]
    ray = R[:, 2]

    # One implicit Newton step follows the hit point along the viewing ray.
    def photo(q, dy):
        d, g = differential(pts, q)
        k = np.maximum(0.25, np.sum(g * ray, axis=1))
        _, g = differential(pts - ray * (d / k)[:, None], q)
        N = np.einsum("nij,nj->ni", R, g) / np.maximum(
            np.linalg.norm(g, axis=1, keepdims=True), 0.1
        )
        pred = np.maximum(N @ lit[:3] + lit[3] + N[:, 1] * dy, N @ dark[:3] + dark[3])
        return pred - gray

    return photo


def build(m, vs):
    n = len(vs[0].mask)
    cx, cy, r = body(vs)
    mid = (n - 1) / 2
    origin = np.array([cx - mid, 0, cy - mid])
    p = m.vertices * (n / 2) - origin
    rho = np.hypot(p[:, 0], p[:, 2])
    pts = p[rho > r + max(6, 0.2 * r)]
    if len(pts) < 350:
        raise ValueError("No long side feature")
    pts = pts[:: max(1, len(pts) // 6000)]
    x, y, z = pts.T
    theta = np.arctan2(z.mean(), x.mean())
    w = np.percentile(abs(z * np.cos(theta) - x * np.sin(theta)), 88)
    h = (y.max() + y.min()) / 2
    bend = np.ptp(y) / 2 - w
    if not 3 < w < 0.34 * r or bend < 1.8 * w:
        raise ValueError("Unsupported extension")
    a = np.r_[theta, r - 2, h, bend, np.zeros(8), w, np.zeros(7)]
    scale = np.r_[0.16, w, w, w, np.ones(8) * w, 0.45 * w, np.ones(7) * 0.6 * w]
    lo, hi = a - scale, a + scale
    weights = np.array([0.3, 0.4, 0.7, 1.1, 2, 0.7, 1.1, 2])

    def reg(q):
        return np.r_[weights * q[4:12], weights[1:] * q[13:], (q[0] - theta) * 20]

    def surface(q):
        return np.r_[field(pts, q), reg(q) * 2]

    a = least_squares(
        surface, a, bounds=(lo, hi), loss="soft_l1", f_scale=0.28, max_nfev=35
    ).x
    if np.median(abs(field(pts, a))) > 1.3:
        raise ValueError("Poor surface support")
    rays = []
    signs = []
    for v in vs:
        if v.name in ("right", "back"):
            continue
        edge = nd.binary_dilation(v.mask, iterations=2) ^ nd.binary_erosion(
            v.mask, iterations=2
        )
        y, x = np.where(edge)
        base = np.c_[x - mid, mid - y, np.zeros(len(x))] @ v.R - origin
        outside = (
            np.linalg.norm(base @ v.R[:2].T, axis=1)
            if v.name == "top"
            else abs(base @ v.R[0])
        )
        ok = outside > r + 0.24
        if ok.sum() > 1200:
            raise ValueError("Complex silhouette")
        rays.append(
            base[ok, None, :] + np.arange(-mid, mid + 1)[None, :, None] * v.R[2]
        )
        signs.append(np.where(v.mask[y[ok], x[ok]], 1.0, -1.0))
    rays = np.vstack(rays)
    signs = np.concatenate(signs)
    if len(rays) < 120:
        raise ValueError("Insufficient outline")
    flat = rays.reshape(-1, 3)

    # Recompute the nearest point on each silhouette ray between solves.
    def closest(a):
        d = field(flat, a).reshape(rays.shape[:2])
        d[rays[:, :, 0] * np.cos(a[0]) + rays[:, :, 2] * np.sin(a[0]) < r - 1] = np.inf
        return d, d.argmin(1)

    idx = np.arange(len(rays))

    def loss(q):
        e = field(points, q) * signs[ok]
        return np.r_[np.maximum(e + 0.05, 0), 0.09 * reg(q), 0.12 * (q - a)]

    for _ in range(8):
        d, ids = closest(a)
        ok = abs(d[idx, ids]) < 4
        if ok.sum() < 110:
            raise ValueError("Missing contour constraints")
        points = rays[idx[ok], ids[ok]]

        a = least_squares(loss, a, bounds=(lo, hi), max_nfev=20).x
    b = basis(np.linspace(-1.7, 1.7, 121))

    def mesh(q):
        width = b @ q[12:]
        extent = np.max(abs(b @ q[4:12]) + width)
        if np.min(width) < 1.5 or np.max(width) > 0.61 * q[3] or extent > 0.42 * r:
            raise ValueError("Unstable cross section")
        angle, end, h, bend = q[:4]
        bounds = np.array([angle, 0, end, h, 0, bend, extent, 0])
        return replace(
            m,
            vs,
            (p, rho, r, bounds, None),
            implicit=lambda grid, _: field(grid, q),
            tube_width=np.median(width),
        )

    obj = mesh(a)
    photo = observations(obj, vs, origin, r)
    for _ in range(2):

        def joint(q):
            return np.r_[loss(q[:-1]) * 110, photo(q[:-1], q[-1]), q[-1] * 0.6]

        result = least_squares(
            joint,
            np.r_[a, 0],
            bounds=(np.r_[lo, -18], np.r_[hi, 18]),
            loss="soft_l1",
            f_scale=2,
            max_nfev=15,
        )
        a = result.x[:-1]
        _, ids = closest(a)
        points = rays[idx[ok], ids[ok]]
    return mesh(a), a, float(result.x[-1])


def local_score(m, b, vs):
    """Fit lighting on the other four views, score identical exposed pixels."""
    from ..fusion.clay_math import pooled_light

    n = len(vs[0].mask)
    cx, cy, r = body(vs)
    mid = (n - 1) / 2
    origin = np.array([cx - mid, 0, cy - mid])
    data = []
    for v in vs:
        x, y = np.indices(v.mask.shape)[::-1]
        use = nd.binary_erosion(v.mask)
        region = np.zeros_like(use)
        samples = []
        for obj in (m, b):
            depth, N = obj.render(v.name, n)
            pos = (
                np.stack([x - mid, mid - y, np.where(np.isfinite(depth), depth, 0)], 2)
                @ v.R
                - origin
            )
            region |= np.hypot(pos[:, :, 0], pos[:, :, 2]) > r + 2
            use &= np.isfinite(depth)
            samples.append(N)
        use &= region
        data.append((*(N[use] for N in samples), v.rgb.mean(2)[use]))

    def errors(k):
        values = []
        for i, (A, B, img) in enumerate(data):
            lit, dark = pooled_light(
                [(d[k], d[2]) for j, d in enumerate(data) if j != i]
            )
            N = (A, B)[k]
            pred = np.maximum(N @ lit[:3] + lit[3], N @ dark[:3] + dark[3])
            values.append(np.minimum(abs(pred - img), 50).sum())
        return np.array(values)

    return errors(0), errors(1), [len(d[2]) for d in data]


def refine(m, vs):
    import trimesh

    from ..fusion.clay import measure
    from ..mesh import Mesh
    from ..mesh.surface import conflicts

    euler = len(m.vertices) - len(m.faces) // 2
    if len(m.faces) % 2 or m.colors is not None or euler not in (0, 2):
        raise ValueError("Expected an unpainted body with at most one loop")
    m = Mesh(m.vertices.astype("f").astype(float), m.faces)

    def errors(obj):
        return np.array(
            [
                (v.mask ^ np.isfinite(obj.render(v.name, len(v.mask))[0])).sum()
                for v in vs
            ]
        )

    old = errors(m)
    if old.sum() < 0.18 * len(vs[0].mask):
        raise ValueError("Small outline residual")
    b, a, dy = build(m, vs)
    tm = trimesh.Trimesh(b.vertices, b.faces, process=False)
    if (
        not tm.is_volume
        or tm.body_count != 1
        or tm.euler_number != 0
        or len(conflicts(b.vertices, b.faces)[0])
    ):
        raise ValueError("Invalid loop")
    new = errors(b)
    if np.any(new > old) or new.sum() > 0.65 * old.sum() or (new < old).sum() < 2:
        raise ValueError("Inconsistent outline gain")
    start, end, counts = local_score(m, b, vs)
    if (
        end.sum() > 0.65 * start.sum()
        or end.sum() > 3 * sum(counts)
        or (end < start).sum() < 3
        or np.any(end > start + 50)
    ):
        raise ValueError("Insufficient local shading evidence")
    before, after = measure(m, vs), measure(b, vs)
    if after > 1.1 * before:
        raise ValueError("Large global shading loss")
    return b, dict(
        selected=True,
        euler_before=euler,
        euler_after=0,
        parameters=a.tolist(),
        light_delta=dy,
        mask_before=old.tolist(),
        mask_after=new.tolist(),
        local_before=float(start.sum() / sum(counts)),
        local_after=float(end.sum() / sum(counts)),
        samples=counts,
        photo_before=before,
        photo_after=after,
    )
