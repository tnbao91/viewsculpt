"""Inpaint a supporting surface, then union the fitted detail with that surface."""

import numpy as np
import trimesh
from lamp import at, lights
from lod_repair import fix
from part_evidence import evidence
from part_fit import depth, parts, plausible, refine, shape
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import spsolve

from viewsculpt import Mesh


def infer(src, views):
    size = len(views[0].mask)
    light = lights(src, views)
    renders = [src.render(v.name, size)[0] for v in views]
    result = []
    for p in parts(views[0], at(light, views[0].name)):
        fit = depth(p, views, renders, light)
        if fit is None:
            continue
        _, z, score, _, _ = fit
        votes, area = score.sum(0)
        if votes < 20 or votes < area * 0.25:
            continue
        candidate = refine(p, z, views, renders, light)
        if not plausible(candidate, size):
            continue
        evidence_rows = evidence(candidate, views, renders, light)
        if any(
            err < 5 and contrast > 8 and edge > 4 and similarity > 0.3
            for _, _, err, contrast, edge, similarity in evidence_rows
        ):
            result.append(candidate)
    return result


def blank(src, params, size, scale, clearance=None):
    v = src.vertices * size / 2
    f = src.faces
    mask = np.zeros(len(v), bool)
    for p in params:
        center, Q = shape(p[:7], p[7], size)
        d = v - center
        r2 = (d[:, 0] / p[2]) ** 2 + (d[:, 1] / p[3]) ** 2
        mask |= (r2 < scale**2) & (d[:, 2] > -p[4] * 1.2)
    i, j = f.ravel(), np.roll(f, 1, axis=1).ravel()
    A = coo_matrix((np.ones(len(i)), (i, j)), shape=(len(v),) * 2).tocsr()
    L = diags(A.sum(1).A1) - A
    v[mask] = spsolve(L[mask][:, mask], A[mask][:, ~mask] @ v[~mask])
    if clearance is not None:
        for p in params:
            center, _ = shape(p[:7], p[7], size)
            x, y, z = (v - center).T
            r = np.hypot(x / p[2], y / p[3])
            target = x * p[5] / p[2] + y * p[6] / p[3] + p[4] * clearance
            w = np.clip((1.36 - r) / 0.42, 0, 1)
            v[:, 2] -= (
                np.minimum(np.maximum(0, z - target), p[4])
                * w
                * w
                * (3 - 2 * w)
                * (z < 2 * p[4])
            )
    return fix(Mesh(v * 2 / size, f))[0]


def solid(p, size):
    center, Q = shape(p[:7], p[7], size)
    sphere = trimesh.creation.icosphere(subdivisions=3)
    sphere.vertices = (sphere.vertices @ np.linalg.cholesky(Q).T + center) * 2 / size
    return sphere


def join(base, params, size):
    objects = [trimesh.Trimesh(base.vertices, base.faces, process=False)] + [
        solid(p, size) for p in params
    ]
    t = trimesh.boolean.union(objects, engine="manifold")
    m = Mesh(np.array(t.vertices), np.array(t.faces, dtype="i"))
    return fix(m)[0]
