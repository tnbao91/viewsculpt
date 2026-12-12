"""Compare deforming low vertices with inserting supported analytic surfaces."""

import numpy as np
import trimesh
from body_field import native, shell
from body_mirror import ramp, spans
from lod_repair import decimate, fix

from viewsculpt import Mesh


def height(profile, views):
    if "half" in profile:
        return profile["half"]
    if not profile["flat"]:
        return profile["height"]
    mask = next(v.mask for v in views if v.name == "front")
    side = next(v.mask for v in views if v.name == "left")
    a, b, r = [profile[k] for k in ("a", "b", "height")]
    start = round(95.5 + profile["floor"] - r)
    last = start
    for y in range(start, start - 32, -1):
        fx, sz = spans(mask[y]), spans(side[y])
        if len(fx) != 2 or len(sz) != 1:
            break
        if (
            abs(np.diff(fx, axis=1).mean() / 2 - a) > 1
            or abs(np.diff(sz).item() / 2 - b) > 1
        ):
            break
        last = y
    return (profile["floor"] + 95.5 - last + r) / 2


def surfaces(profile, views):
    h = height(profile, views)
    a, b, r = [profile[k] for k in ("a", "b", "height")]
    if profile["flat"] and min(a, b, h) <= r:
        raise ValueError("Uncertain planar support")
    rad = np.array([a, h, b])
    for x in profile["x"]:
        center = np.array([x - 95.5, -profile["floor"] + h, profile["z"] - 95.5])
        if not profile["flat"]:
            t = trimesh.creation.icosphere(subdivisions=4)
            t.vertices = t.vertices * rad
        else:
            sphere = trimesh.creation.icosphere(subdivisions=3, radius=r)
            corners = trimesh.creation.box(extents=2 * (rad - r)).vertices
            verts = (corners[:, None, :] + sphere.vertices).reshape(-1, 3)
            t = trimesh.convex.convex_hull(verts)
        yield center, rad, Mesh((t.vertices + center) / 96, t.faces)


def vector(v, center, rad, profile):
    q = v - center
    if profile["flat"]:
        r = profile["height"]
        k = np.clip(q, -rad + r, rad - r)
        unit = q - k
        mag = np.linalg.norm(unit, axis=1)
        direction = unit / np.maximum(mag[:, None], 0.001)
        distance = mag - r
    else:
        norm = np.linalg.norm(q / rad, axis=1)
        n = q / rad**2
        speed = np.maximum(np.linalg.norm(n, axis=1), 0.001)
        direction = n / speed[:, None]
        distance = (norm - 1) * norm / speed
    return distance, direction


def warp(m, profile, views, lift=0.1, reach=0.56, margin=0.0, iterations=6, relax=0):
    v = m.vertices * 96
    origin = v.copy()
    f = m.faces

    def cross(pos):
        a, b, c = pos[f.T]
        return np.cross(b - a, c - a)

    ref = cross(origin)
    pieces = list(surfaces(profile, views))
    if relax:
        from scipy.sparse import coo_matrix, diags, eye
        from scipy.sparse.linalg import factorized

        i, j = f.ravel(), np.roll(f, 1, axis=1).ravel()
        A = coo_matrix((np.ones(len(i)), (i, j)), shape=(len(v),) * 2).tocsr()
        L = eye(len(v), format="csr") - diags(1 / A.sum(1).A1) @ A
        active = -v[:, 1] > profile["floor"] - 2.5 * height(profile, views) - 4
        K = L[:, active]
        smooth = factorized((eye(active.sum()) + relax * K.T @ K).tocsc())
    for _ in range(iterations):
        forces = []
        cost = []
        for center, rad, obj in pieces:
            dist, n = vector(v, center, rad, profile)
            s = (center[1] - v[:, 1]) / rad[1]
            mask = ramp((s + lift) / reach) * ramp((5 - abs(dist)) / 2.25)
            forces.append((-dist - margin)[:, None] * n * mask[:, None])
            cost.append(dist)
        dv = np.where((cost[0] < cost[1])[:, None], forces[0], forces[1]) * 0.65
        if relax:
            proposal = v + dv - origin
            dv[:] = 0
            dv[active] = smooth(proposal[active]) - v[active] + origin[active]
        for attempt in range(45):
            bad = (cross(v + dv) * ref).sum(1) < 0.1 * (ref**2).sum(1)
            if not bad.any():
                break
            dv[np.unique(f[bad])] *= 0.45 if attempt < 4 else 0.0
        else:
            raise ValueError("Flips")
        v += dv
    return fix(Mesh(v / 96, f))[0]


def insert(m, profile, views, cut=None, shrink=None, relax=0, lift=0.8):
    if shrink is not None:
        m = warp(m, profile, views, lift=lift, reach=0.8, margin=shrink, relax=relax)
    base = native(m)
    h = height(profile, views)
    if cut is not None:
        seam = (-profile["floor"] + h * cut) / 96
        base = base.trim_by_plane((0, 1, 0), seam)
    for _, _, ball in surfaces(profile, views):
        base += native(ball)
    out = shell(base)
    a, b, c = out.vertices[out.faces.T]
    if np.any(np.linalg.norm(np.cross(b - a, c - a), axis=1) < 2e-12):
        # Simplify boolean slivers below 0.001 px, then run normal export validation.
        out = shell(base.simplify(1e-5))
    if len(out.faces) > 80000:
        out = decimate(out, 80000)
    return fix(out)[0]
