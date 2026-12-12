"""Recover the inside of deep cylindrical vessels with side attachments."""

import numpy as np
from scipy import ndimage as nd

from ..inputs.images import ROT
from ..mesh import Mesh
from ..mesh.surface import conflicts
from . import meridian
from .grooves import boundary


def body(views, *, plain=False):
    by = {a.name: a for a in views}
    if set(by) != {"front", "back", "left", "right", "top"}:
        raise ValueError("Five views needed")
    mask = by["top"].mask
    n = len(mask)
    y, x = np.indices(mask.shape)
    dist = nd.distance_transform_edt(mask)
    cy, cx = np.unravel_index(dist.argmax(), dist.shape)
    r = dist.max()
    if r < 26 or not (0.96 if plain else 1.025) < mask.sum() / (np.pi * r * r) < 1.35:
        raise ValueError("No dominant disk with attachment")
    # Fit edge crossings halfway between neighboring foreground and background pixels.
    a, b = np.where(mask[:, 1:] != mask[:, :-1])
    c, d = np.where(mask[1:] != mask[:-1])
    u, v = np.r_[b + 0.5, d], np.r_[a, c + 0.5]
    for tol in (2.0, 1.0, 0.8):
        q = abs(np.hypot(u - cx, v - cy) - r) < tol
        if q.sum() < 5 * r:
            raise ValueError("Missing circular rim")
        cx, cy, k = np.linalg.lstsq(
            np.c_[2 * u[q], 2 * v[q], np.ones(q.sum())],
            u[q] ** 2 + v[q] ** 2,
            rcond=None,
        )[0]
        r = np.sqrt(max(0, k + cx**2 + cy**2))
    rho = np.hypot(x - cx, y - cy)
    if np.any((rho < r - 0.9) & ~mask):
        raise ValueError("Incomplete top")
    limits = []
    for name, center in zip(
        ("front", "back", "left", "right"), (cx, n - 1 - cx, cy, n - 1 - cy)
    ):
        rows = np.where(by[name].mask)[0]
        if not len(rows):
            raise ValueError("Missing wall")
        a, b = rows.min(), rows.max()
        limits.append((a, b))
        core = by[name].mask[a + 3 : b - 2]
        if len(core) < r or not core[:, abs(np.arange(n) - center) < r - 1].all():
            raise ValueError("Interrupted wall")
        if (abs(core[-8:].sum(1) - 2 * r) < 2).sum() < 6:
            raise ValueError("Unconfirmed cylinder")
    if np.ptp(limits, axis=0).max() > 1:
        raise ValueError("Inconsistent height")
    return cx, cy, r


def replace(m, n, cx, cy, r, rim, rad, z, depth, *, seam=None):
    try:
        import manifold3d
    except ImportError as exc:
        raise ValueError("Requires surface extra") from exc
    mid = (n - 1) / 2
    center = np.array([cx - mid, mid - cy])
    xyz = m.vertices @ ROT["top"].T * (n / 2)
    rho = np.linalg.norm(xyz[:, :2] - center, axis=1)
    bottom = m.render("bottom", n)[0]
    lower = -nd.map_coordinates(
        bottom, [mid + xyz[:, 1], mid + xyz[:, 0]], order=0, cval=0
    )
    # Move the seam below the lip, keeping all exterior triangles in place.
    radius = np.interp(-depth, z, rad) if seam is None else seam
    cut = ((rho < radius) & (xyz[:, 2] > lower + 3))[m.faces].any(1)
    loop = boundary(m.faces[cut])
    if abs(xyz[loop, 2] - rim).max() > depth + 4 or rho[loop].max() > r - 0.5:
        raise ValueError("Unstable rim")
    start = radius - 1.25
    if start < 0.48 * r or np.interp(start, rad, z) < -0.25 * r:
        raise ValueError("No safe space for seam")
    count = int(np.ceil(2 * np.pi * start))
    theta = np.arange(count) * 2 * np.pi / count
    unit = np.c_[np.cos(theta), np.sin(theta)]
    radii = np.r_[start, rad[(rad < start - 0.3) & (rad > 1.5)][::-1]]
    points = center + radii[:, None, None] * unit
    heights = np.repeat(rim + np.interp(radii, rad, z), count)
    rings = np.c_[points.reshape(-1, 2), heights]
    ids = np.arange(len(rings)).reshape(-1, count) + len(xyz)
    f = manifold3d.triangulate([xyz[loop, :2], points[0, ::-1]])
    bridge = np.r_[loop, ids[0, ::-1]][f]
    a, b = ids[:-1].ravel(), ids[1:].ravel()
    c, d = np.roll(ids, -1, axis=1)[:-1].ravel(), np.roll(ids, -1, axis=1)[1:].ravel()
    hub = len(xyz) + len(rings)
    faces = np.vstack(
        [
            m.faces[~cut],
            bridge,
            np.c_[a, c, b],
            np.c_[b, c, d],
            np.c_[ids[-1], np.roll(ids[-1], -1), np.full(count, hub)],
        ]
    )
    used, idx = np.unique(faces.ravel(), return_inverse=True)
    verts = (
        np.vstack([xyz, rings, np.r_[center, rim + z[0]]])[used] @ ROT["top"] * (2 / n)
    )
    out = Mesh(verts.astype("f").astype(float), idx.reshape(-1, 3))
    if 2 * len(verts) - len(faces) != 2 * len(xyz) - len(m.faces) or len(
        conflicts(out.vertices, out.faces)[0]
    ):
        raise ValueError("Invalid replacement")
    return out


def recover(m, views):
    """Require a deep, lit cavity, preserve all exterior depth samples."""
    if m.colors is not None:
        raise ValueError("Repair before painting")
    top, cx, cy, r, rim, lit, dark = meridian.cylinder(views, body=body(views))
    n = len(top.mask)
    gray = top.rgb.mean(2)
    y, x = np.indices(gray.shape)
    rho = np.hypot(x - cx, y - cy)
    floor = -m.render("bottom", n)[0][::-1]
    inside = rho < 0.88 * r
    if not np.isfinite(floor[inside]).all():
        raise ValueError("Open bottom")
    clearance = rim - floor[inside].max()
    rad, z, loss = meridian.trace(gray, cx, cy, r, lit, dark, max_depth=clearance - 2)
    if -z[0] < r or loss > 1.35:
        raise ValueError("Uncertain deep cavity")
    before = m.render("top", n)
    core = rho < 0.18 * r
    if (
        not np.all(np.isfinite(before[0][inside]))
        or np.median(before[0][core]) - rim - z[0] < 0.15 * r
    ):
        raise ValueError("No evidence of shallow reconstruction")

    def residual(render):
        N = render[1][inside]
        g = np.maximum(N @ lit[:3] + lit[3], N @ dark[:3] + dark[3])
        return float(np.minimum(abs(g - gray[inside]), 20).mean())

    old = residual(before)
    for depth in (2, 3, 4.5, 6):
        try:
            b = replace(m, n, cx, cy, r, rim, rad, z, depth)
            validate(m, b, n, rho, r)
        except ValueError:
            continue
        new = residual(b.render("top", n))
        if new < min(0.65 * old, 3.0):
            break
    else:
        raise ValueError("No safe cavity repair with shading gain")
    return b, dict(
        selected=True,
        method="deep",
        depth=float(-z[0]),
        cx=float(cx),
        cy=float(cy),
        score=loss,
        shading_before=old,
        shading_after=new,
    )


def validate(m, b, n, rho, r, *, max_rim_retreat=0):
    import trimesh

    mesh = trimesh.Trimesh(b.vertices, b.faces, process=False)
    if not mesh.is_volume or mesh.body_count != 1:
        raise ValueError("Open or disconnected wall")
    for name in ROT:
        ref = m.render(name, n)[0]
        alt = b.render(name, n)[0]
        ok = np.isfinite(ref)
        if not np.array_equal(ok, np.isfinite(alt)):
            raise ValueError("Silhouette changed")
        if name == "top":
            ok &= rho > r
        if max_rim_retreat and name in ("front", "left", "right", "back"):
            # Only the first raster row can graze the seam on the rim.
            row = np.flatnonzero(ok.any(1))[0]
            if np.max(ref[row, ok[row]] - alt[row, ok[row]]) > max_rim_retreat:
                raise ValueError("Excessive rim motion")
            ok[row] = False
        if np.max(abs(ref[ok] - alt[ok]), initial=0) > 0.05:
            raise ValueError("Exterior changed")
