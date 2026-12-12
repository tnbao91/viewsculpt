"""Fit the local support height before joining round tubes."""

import numpy as np
import trimesh
from curve_fit import spline
from inverse import fragments
from lod_repair import fix
from scipy import ndimage as nd
from scipy.sparse import coo_matrix, diags, vstack
from scipy.sparse.linalg import spsolve
from scipy.spatial import cKDTree

from viewsculpt import Mesh
from viewsculpt.images import unit


def paths(rows, size):
    mid = (size - 1) / 2
    result = []
    for row in rows:
        if "independent" in row:
            for params in row["independent"]:
                p = spline(37) @ np.array(params)
                result.append(((p - mid) * np.array([1, -1, 1]), row["radius"]))
            continue
        for sign in [1, -1]:
            p = spline(37) @ np.asarray(row["points"])
            p[:, 0] = row["center"] + (p[:, 0] - row["center"]) * sign
            if sign < 0:
                p[:, 2] += row.get("dz", 0.0)
            result.append(((p - mid) * np.array([1, -1, 1]), row["radius"]))
    return result


def tube(path, r, count=14):
    # Use a moving frame, end in two rounded caps.
    t = unit(np.gradient(path, axis=0))
    normal = unit(np.cross(t, [0.0, 0.0, 1.0]))
    b = np.cross(t, normal)
    phi = np.linspace(0, 2 * np.pi, count, endpoint=False)
    dirs = (
        normal[:, None] * np.cos(phi)[None, :, None]
        + b[:, None] * np.sin(phi)[None, :, None]
    )
    rings = path[:, None] + r * dirs
    ends = []
    for i, s in [(0, -1), (-1, 1)]:
        ends.append(
            [
                path[i] + r * (dirs[i] * np.cos(a) + s * t[i] * np.sin(a))
                for a in np.arange(1, 4) * np.pi / 8
            ]
        )
    rings = np.concatenate([ends[0][::-1], rings, ends[1]])
    v = np.vstack([rings.reshape(-1, 3), path[0] - t[0] * r, path[-1] + t[-1] * r])
    i = np.arange((len(rings) - 1) * count)
    j = np.where(i % count == count - 1, i - count + 1, i + 1)
    a = i[:count]
    b = j[:count]
    last = (len(rings) - 1) * count
    faces = np.vstack(
        [
            np.c_[i, j, i + count],
            np.c_[j, j + count, i + count],
            np.c_[b, a, a * 0 + len(v) - 2],
            np.c_[a + last, b + last, a * 0 + len(v) - 1],
        ]
    )
    m = trimesh.Trimesh(v, faces, process=False)
    assert m.is_volume
    return m


def support(obj, lines, size, clearance=0.1, cotan=0, locked=None):
    v = obj.vertices * (size / 2)
    f = obj.faces
    n = size * 3
    idx, _, z = fragments(v * 3, f, n)
    k = (n - 1) / 2
    depth = nd.map_coordinates(z / 3, [k - v[:, 1] * 3, k + v[:, 0] * 3], order=1)
    xyz = np.vstack([p for p, r in lines])
    dist = cKDTree(xyz).query(v)[0]
    active = (dist < 8) & (abs(depth - v[:, 2]) < 1.6)
    if locked is not None:
        active &= ~locked
    i = f.ravel()
    j = np.roll(f, 1, axis=1).ravel()
    A = coo_matrix((np.ones(len(i)), (i, j)), shape=(len(v),) * 2).tocsr()
    L = diags(A.sum(1).A1) - A
    if cotan:
        import igl

        L = -igl.cotmatrix(v, f).tocsr() * cotan
    # Barycentric attachment constraints at subpixel positions on the current surface.
    tri = idx[
        np.rint(k - xyz[:, 1] * 3).astype(int), np.rint(k + xyz[:, 0] * 3).astype(int)
    ]
    if (tri < 0).any():
        raise ValueError("Ridge outside silhouette")
    a, b, c = v[f[tri], :2].transpose(1, 0, 2)
    mat = np.stack([b - a, c - a], axis=2)
    bc = np.linalg.solve(mat, (xyz[:, :2] - a)[..., None])[..., 0]
    weights = np.c_[1 - bc.sum(1), bc]
    C = coo_matrix(
        (weights.ravel(), (np.repeat(np.arange(len(xyz)), 3), f[tri].ravel())),
        shape=(len(xyz), len(v)),
    ).tocsr()
    M = vstack([L[active], C * 5, diags(np.clip((dist - 1) * 0.17, 0.12, 1.5))]).tocsr()
    y = np.r_[
        -(L @ v[:, 2])[active],
        (xyz[:, 2] - clearance - C @ v[:, 2]) * 5,
        np.zeros(len(v)),
    ]
    B = M[:, active]
    v[active, 2] += spsolve((B.T @ B).tocsc(), B.T @ y)
    return fix(Mesh(v * 2 / size, f))[0]


def build(obj, lines, size, clearance=0.1, cotan=0, locked=None):
    base = support(obj, lines, size, clearance, cotan, locked)
    t = trimesh.Trimesh(base.vertices * size / 2, base.faces, process=False)
    shapes = [tube(p, r) for p, r in lines]
    merged = trimesh.boolean.union([t, *shapes], engine="manifold")
    return fix(
        Mesh(np.array(merged.vertices) * 2 / size, np.array(merged.faces, dtype="i"))
    )[0]
