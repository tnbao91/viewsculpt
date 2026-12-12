"""Correct a cylindrical side only when the images support an unbroken wall."""

import numpy as np
from scipy import ndimage as nd

from ..mesh import Mesh, normals
from ..mesh.surface import guard
from .deep import body
from .grip import field, preserve


def evidence(m, vs, a, origin, r):
    # Compare each column with its median over visible wall samples. The light
    # need not match between cameras, only along the height of a straight wall.
    angle = a[0]
    axis = np.array([np.cos(angle), 0, np.sin(angle)])
    count = 0
    for v in vs:
        if v.name == "top":
            continue
        n = len(v.mask)
        mid = (n - 1) / 2
        j, i = np.where(v.mask)
        gray = v.rgb.mean(2)
        u = i - mid - origin @ v.R[0]
        z = np.sqrt(np.maximum(0, r * r - u * u))
        along = u * (v.R[0] @ axis) + z * (v.R[2] @ axis)
        ok = (
            (abs(u) < 0.97 * r)
            & (along > -0.5 * r)
            & (j > j.min() + 4)
            & (j < j.max() - 4)
        )
        depth = m.render(v.name, n)[0]
        ok &= abs(depth[j, i] - origin @ v.R[2] - z) < min(7, 0.17 * r)
        # Ignore the tube feet and pixels occluded by the outer bend.
        ok &= (field(np.c_[u, mid - j, z] @ v.R, a) > 5) | (along < 0)
        ref = np.zeros(n)
        for col in np.unique(i[ok]):
            ref[col] = np.median(gray[j[ok & (i == col)], col])
        detail = np.zeros_like(gray)
        detail[j[ok], i[ok]] = abs(gray[j[ok], i[ok]] - ref[i[ok]]) > 6
        if nd.uniform_filter(detail, 5).max() > 0.4:
            raise ValueError("Wall detail in " + v.name)
        count += int(np.count_nonzero(ok & (along > 0.75 * r)))
    if count < 120:
        raise ValueError("Insufficient visible wall")
    return count


def propose(m, vs, a, wide):
    angle, offset, _, height, straight, bend, width = a
    n = len(vs[0].mask)
    mid = (n - 1) / 2
    cx, cy, r = body(vs)
    origin = np.array([cx - mid, 0, cy - mid])
    samples = evidence(m, vs, a, origin, r)
    p = m.vertices * (n / 2) - origin
    x, y, z = p.T
    radial = np.hypot(x, z)
    error = radial - r
    across = z * np.cos(angle) - x * np.sin(angle) - offset
    along = x * np.cos(angle) + z * np.sin(angle)
    gap = straight + bend - width
    if wide:
        weight = np.clip(along / r + 0.5, 0, 1)
        weight *= np.clip((np.minimum(y.max() - y, y - y.min()) - 2) / 13.0, 0, 1)
    else:
        weight = np.clip((0.56 * r - abs(across)) / (0.22 * r), 0, 1)
        weight *= np.clip((gap + 9 - abs(y - height)) / 11.0, 0, 1)
        weight[along < 0.78 * r] = 0
    weight *= np.clip((0.1 * r - abs(error)) / 1.3, 0, 1)
    weight *= np.clip((field(p, a) - 1.5) / 2.5, 0, 1)
    # A thin-walled object may also have inward-facing vertices near this radius.
    N = normals(p, m.faces)
    weight[(N[:, 0] * x + N[:, 2] * z) < 0.1 * r] = 0
    idx = weight > 0
    if idx.sum() < 120:
        raise ValueError("Small wall segment")
    v = m.vertices.copy()
    shift = -weight[idx] * error[idx]
    v[idx] += (
        np.c_[x[idx], np.zeros(idx.sum()), z[idx]]
        * (shift / radial[idx])[:, None]
        * (2 / n)
    )
    for _ in range(3):
        v = preserve(m.vertices, v, m.faces, idx)
        v, report = guard(m.vertices, v, m.faces)
        if not report["changed"]:
            break
    return Mesh(v, m.faces), samples


def refine(m, vs, a):
    from ..fusion.clay import measure

    n = len(vs[0].mask)

    def errors(obj):
        return np.array(
            [(v.mask ^ np.isfinite(obj.render(v.name, n)[0])).sum() for v in vs]
        )

    def normal(obj):
        u, v, w = obj.vertices[obj.faces.T]
        return np.cross(v - u, w - u)

    old = errors(m)
    before = measure(m, vs)
    original = normal(m)
    best = before * 0.99
    result = None
    for wide in (False, True):
        obj, count = propose(m, vs, a, wide)
        if np.any(
            (original * normal(obj)).sum(1) < 0.15 * (original * original).sum(1)
        ):
            continue
        new = errors(obj)
        if np.any(new > old):
            continue
        loss = measure(obj, vs)
        if loss < best:
            result = (
                obj,
                dict(
                    selected=True,
                    samples=count,
                    wide=wide,
                    photo_before=before,
                    photo_after=loss,
                    mask_before=old.tolist(),
                    mask_after=new.tolist(),
                ),
            )
            best = loss
    if result is None:
        raise ValueError("No supported wall improvement")
    return result
