"""Local relaxation at the intersection of a fitted tube and vessel."""

import numpy as np

from ..mesh import Mesh, normals
from ..mesh.surface import conflicts
from ..refinement.fairing import pin
from .grip import field, fit


def proposal(m, vs, params, blend=0.85):
    p, rho, r, a, errors = params
    angle, offset, end, height, straight, bend, width = a
    n = len(vs[0].mask)
    x, y, z = p.T
    along = x * np.cos(angle) + z * np.sin(angle)
    d = field(p, a)
    wall = rho - r
    t = np.maximum(abs(wall), abs(d))
    w = np.clip((1.45 - t / width) / 1.05, 0, 1)
    w *= np.clip((np.minimum(y.max() - y, y - y.min()) - 2) / 4, 0, 1)
    w *= np.clip((along - r + width) / (0.6 * width), 0, 1)
    w *= np.clip(
        (abs(y - height) - 0.53 * (straight + bend)) / (0.24 * (straight + bend)), 0, 1
    )
    # Extend projection only where the exposed tube still deviates from its
    # fitted surface. Points far from that tube can be independent relief.
    farther = np.clip((wall - 1) / 3, 0, 1) * np.clip(
        (width * 0.75 - abs(d)) / (0.4 * width), 0, 1
    )
    if errors[1] > 0.15:
        w = np.maximum(w, farther)
    N = normals(p, m.faces)
    facing = (N[:, 0] * x + N[:, 2] * z) / np.maximum(rho, 1e-6)
    w[(wall < -0.5) & (facing < -0.25)] = 0
    w = w * w * (3 - 2 * w)
    idx = np.flatnonzero(w > 0)
    if not 100 < len(idx) < len(p) * 0.25:
        raise ValueError("Invalid intersection band")
    from scipy.sparse import coo_matrix

    edges = m.faces.ravel()
    kernel = coo_matrix(
        (1 / np.bincount(edges)[edges], (edges, np.roll(m.faces, 1, axis=1).ravel())),
        shape=(len(p),) * 2,
    ).tocsr()[idx]
    q = p.copy()

    def sdf(v):
        g = np.hypot(v[:, 0], v[:, 2]) - r
        t = field(v, a)
        return -blend * np.logaddexp(-g / blend, -t / blend)

    # Redistribute vertices tangentially. A small normal component damps
    # wrinkles while the field projection holds the tube and wall in place.
    for _ in range(32):
        v = q[idx]
        smooth = kernel @ q - v
        grad = np.column_stack(
            [(sdf(v + e) - sdf(v - e)) / 0.002 for e in np.eye(3) * 0.001]
        )
        delta = grad * (sdf(v) / np.maximum(0.35, (grad**2).sum(1)))[:, None]
        tangent = (
            smooth
            - grad
            * ((smooth * grad).sum(1) / np.maximum(0.35, (grad**2).sum(1)))[:, None]
        )
        motion = 0.55 * tangent + 0.11 * smooth - 0.68 * delta
        length = np.linalg.norm(motion, axis=1)
        q[idx] = (
            v
            + motion
            * np.minimum(1, 0.55 / np.maximum(length, 1e-6))[:, None]
            * w[idx, None]
        )
    out = m.vertices.copy()
    out[idx] += (q[idx] - p[idx]) * 2 / n
    from ..mesh.surface import guard
    from .grip import preserve

    out = preserve(m.vertices, out, m.faces, w > 0)
    for _ in range(4):
        out, report = guard(m.vertices, out, m.faces)
        if not report["changed"]:
            break
        out = preserve(m.vertices, out, m.faces, w > 0)
    b = Mesh(out, m.faces)
    for _ in range(3):
        t = pin(m, b, vs)
        if t is b:
            break
        b = t
    return protect(m, b, vs)


def protect(m, b, vs):
    n = len(vs[0].mask)
    # Near grazing angles the frontmost face may switch after pinning.
    # Protect the entire projected neighborhood of remaining errors.
    from scipy.spatial import cKDTree

    lock = np.ones(len(m.vertices))
    for view in vs:
        old, new = [np.isfinite(obj.render(view.name, n)[0]) for obj in (m, b)]
        row, col = np.where((old == view.mask) & (new != view.mask))
        if not len(row):
            continue
        mid = (n - 1) / 2
        tree = cKDTree(np.c_[col - mid, mid - row])
        xy = m.vertices @ view.R[:2].T * n / 2
        lock = np.minimum(lock, np.clip((tree.query(xy)[0] - 2) / 4, 0, 1))
    if lock.min() < 1:
        coords = (
            m.vertices
            + (b.vertices - m.vertices) * (lock * lock * (3 - 2 * lock))[:, None]
        )
        b = Mesh(coords.astype("f").astype(float), m.faces)
    return b


def refine(m, vs):
    from ..fusion.sweep import illumination

    if m.colors is not None or len(m.faces) != 2 * len(m.vertices):
        raise ValueError("Expected an unpainted single loop")
    m = Mesh(m.vertices.astype("f").astype(float), m.faces)
    params = fit(m, vs)
    _, _, r, a, errors = params
    if errors[1] > 1.25 or a[5] < 0.8 * a[-1]:
        raise ValueError("Unreliable attachment")
    b = proposal(m, vs, params)
    if len(conflicts(b.vertices, b.faces)[0]):
        raise ValueError("Intersection after pinning")

    def area(obj):
        x, y, z = obj.vertices[obj.faces.T]
        return np.cross(y - x, z - x)

    start = area(m)
    if np.any((area(b) * start).sum(1) < 0.1 * (start * start).sum(1)):
        raise ValueError("Unsafe triangle motion")
    lit, dark = illumination(m, vs)[2]
    gains = {}
    masks = {}
    for view in vs:

        def loss(obj):
            depth, N = obj.render(view.name, len(view.mask))
            mask = np.isfinite(depth)
            shade = np.maximum(N @ lit[:3] + lit[3], N @ dark[:3] + dark[3])
            residual = np.minimum(abs(shade - view.rgb.mean(2)), 50)
            return np.where(
                mask & view.mask, residual, 50 * (mask ^ view.mask)
            ).sum(), mask

        old, ma = loss(m)
        new, mb = loss(b)
        if ((ma == view.mask) & (mb != view.mask)).any():
            raise ValueError("New silhouette error")
        masks[view.name] = int((ma != mb).sum())
        gains[view.name] = float(old - new)
    if (
        sum(gains.values()) < 300
        or sum(v > 50 for v in gains.values()) < 2
        or min(gains.values()) < -0.5 * sum(gains.values())
    ):
        raise ValueError("Insufficient joint evidence")
    return b, dict(selected=True, gains=gains, corrected=masks, parameters=a.tolist())
