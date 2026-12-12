"""Replace an unreliable side loop while retaining the surrounding vessel."""

import numpy as np
from scipy.ndimage import gaussian_filter
from skimage.measure import marching_cubes

from ..geometry.grip import field, fit
from ..geometry.grooves import boundary
from ..mesh import Mesh
from ..mesh.surface import conflicts


def replace(m, vs, params, margin=7, *, implicit=field, tube_width=None):
    try:
        import manifold3d
    except ImportError as exc:
        raise ValueError("Missing manifold3d for wall triangulation") from exc
    p, rho, r, a, errors = params
    angle, offset, end, h, straight, bend, width, slope = a[:8]
    n = len(vs[0].mask)
    c, t = np.cos(angle), np.sin(angle)
    basis = np.array([[c, 0, t], [0, 1, 0], [-t, 0, c]])
    # The top rim's least-squares radius can miss an entire column at tangency.
    origin = m.vertices[0] * n / 2 - p[0]
    for view in vs:
        if view.name not in ("front", "left"):
            continue
        center = (n - 1) / 2 + origin @ view.R[0]
        rows = np.where(view.mask.any(1))[0][3:-3]
        for sign in (-1, 1):
            k = int(round(center + sign * r))
            if (
                0 <= k < n
                and np.mean(view.mask[rows, k]) > 0.88
                and abs(k - center) < r + 0.15
            ):
                r = max(r, abs(k - center) + 0.04)
    coords = p @ basis.T
    u, y, z = coords.T
    arm = straight + bend
    half = width + abs(slope) * 1.4
    dy = arm + half
    dist = np.maximum(abs(z - offset) - half, abs(y - h) - dy)
    cut = (dist < margin) & (u > r - 7)
    remove = cut[m.faces].any(1)
    # An open cup can have a second wall just behind the attachment.
    from ..mesh import normals

    radial = (normals(p, m.faces)[:, [0, 2]] * p[:, [0, 2]]).sum(1) / r
    if np.any(cut & (rho < r - 2) & (radial < -0.5)):
        raise ValueError("Patch reaches inside wall")
    outer = boundary(m.faces[remove])
    if np.min(dist[outer]) < margin - 0.1 or np.max(abs(rho[outer] - r)) > 5:
        raise ValueError("Boundary off wall")
    # Use an independent lattice in the plane of the handle.
    step = 0.8
    lo = np.array([r - 10, h - dy - 3, offset - half - 3])
    hi = [end + bend + half + 4, h + dy + 3, offset + half + 3]
    shape = np.ceil((hi - lo) / step).astype(int) + 1
    if np.any(shape < 3) or np.any(shape > 1024) or np.prod(shape) > 1500000:
        raise ValueError("Unsupported patch extent")
    grid = np.indices(shape, dtype=float).reshape(3, -1).T * step + lo
    xx, yy, zz = grid.T
    width = width if tube_width is None else tube_width
    tube = implicit(grid @ basis, a) - 0.6 / width
    d = np.minimum(np.hypot(xx, zz) - r, np.maximum(tube, r - 0.45 * width - xx))
    d = gaussian_filter(d.reshape(shape), 1 / step)
    d = np.copysign(np.maximum(abs(d), 1e-4), d)
    patch, f, *_ = marching_cubes(d, 0, allow_degenerate=False)
    patch = patch.astype(float) * step + lo
    f = f.copy()
    inner = boundary(f)
    # y cross z points out of the wall.
    poly = [coords[outer, 1:], patch[inner[::-1], 1:]]
    ids = np.r_[outer, inner[::-1] + len(p)]
    join = ids[manifold3d.triangulate(poly, allow_convex=False)]
    v0 = m.vertices.copy()
    weight = np.clip(2 * radial, 0, 1)
    weight *= np.clip((np.minimum(y.max() - y, y - y.min()) - 1.5) / 6, 0, 1)
    weight *= np.clip((5 - abs(rho - r)) / 2, 0, 1)

    weight = weight**2 * (3 - 2 * weight)
    v0[:, [0, 2]] += (
        p[:, [0, 2]] * ((r - rho) * weight / np.maximum(rho, 1e-5))[:, None] * 2 / n
    )
    v = np.vstack((v0, (patch @ basis + (m.vertices[0] * n / 2 - p[0])) * 2 / n))
    ff = np.vstack((m.faces[~remove], f + len(p), join))
    used, idx = np.unique(ff.ravel(), return_inverse=True)
    from ..mesh.surface import guard

    original = v.copy()
    original[: len(m.vertices)] = m.vertices
    ff = idx.reshape(-1, 3)
    from scipy.sparse import coo_matrix

    edges = ff.ravel()
    kernel = coo_matrix(
        (1 / np.bincount(edges)[edges], (edges, np.roll(ff, 1, axis=1).ravel())),
        shape=(len(used),) * 2,
    ).tocsr()
    free = np.r_[weight, np.zeros(len(patch))][used]
    free[np.isin(used, inner + len(p))] = 1
    idx = np.flatnonzero(free > 0)
    pts = v[used] * n / 2 - origin
    anchor = pts[idx].copy()
    for _ in range(14):
        q = pts[idx] + 0.48 * free[idx, None] * (kernel[idx] @ pts - pts[idx])
        q[:, [0, 2]] *= (1 + free[idx] * (r / np.hypot(q[:, 0], q[:, 2]) - 1))[:, None]
        pts[idx] = anchor + (q - anchor) * free[idx, None]
    v[used[idx]] = (pts[idx] + origin) * 2 / n
    fixed, _ = guard(original[used], v[used], ff)
    return Mesh(fixed.astype("f").astype(float), ff)


def refine(m, vs):
    import trimesh

    from ..fusion.clay import measure

    if m.colors is not None or len(m.faces) != 2 * len(m.vertices):
        raise ValueError("Expected an unpainted single loop")
    m = Mesh(m.vertices.astype("f").astype(float), m.faces)

    def errors(obj):
        return np.array(
            [
                (v.mask ^ np.isfinite(obj.render(v.name, len(v.mask))[0])).sum()
                for v in vs
            ]
        )

    old = errors(m)
    if old.sum() < 0.3 * len(vs[0].mask):
        raise ValueError("Small outline residual")
    params = fit(m, vs, taper=True)
    a = params[3]
    if (
        not np.isfinite(a).all()
        or a[5] < 0.8 * a[6]
        or a[6] - 1.5 * abs(a[7]) + min(0, a[8]) < 1
    ):
        raise ValueError("Unstable tube")
    b = replace(m, vs, params)
    tm = trimesh.Trimesh(b.vertices, b.faces, process=False)
    if (
        not tm.is_volume
        or tm.body_count != 1
        or tm.euler_number != 0
        or len(conflicts(b.vertices, b.faces)[0])
    ):
        raise ValueError("Invalid patch")
    new = errors(b)
    if np.any(new > old) or (new < old).sum() < 2 or new.sum() > 0.75 * old.sum():
        raise ValueError("Inconsistent outline gain")
    before, after = measure(m, vs), measure(b, vs)
    if not after < 0.97 * before:
        raise ValueError("Insufficient shading gain")
    return b, dict(
        selected=True,
        parameters=a.tolist(),
        mask_before=old.tolist(),
        mask_after=new.tolist(),
        photo_before=before,
        photo_after=after,
    )
