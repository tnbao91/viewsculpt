"""Fit projected occluding edges to conflicting foreground and background rays."""

import numpy as np
from scipy.spatial import cKDTree

from ..mesh import Mesh
from ..mesh.surface import guard
from ..refinement.detail import diffusion
from .grip import preserve


def pairs(f):
    a = f.ravel()
    b = np.roll(f, -1, axis=1).ravel()
    key = np.minimum(a, b) * (int(a.max()) + 1) + np.maximum(a, b)
    if len(key) % 2:
        raise ValueError("Open surface")
    order = key.argsort().reshape(-1, 2)
    if (
        np.any(key[order[:, 0]] != key[order[:, 1]])
        or np.any(np.diff(key[order[:, 0]]) == 0)
        or np.any(a[order[:, 0]] != b[order[:, 1]])
    ):
        raise ValueError("Nonmanifold edges")
    return order, a, b


def match(v, f, pair, view, wrong):
    mid = (len(wrong) - 1) / 2
    j, i = np.where(wrong)
    if len(j) == 0:
        return None
    xy = np.c_[i - mid, mid - j]
    sign = np.where(view.mask[j, i], 1.0, -1.0)
    projected = v @ view.R[:2].T
    a, b, c = projected[f.T]
    u, w = (b - a).T
    x, y = (c - a).T
    front = u * y > w * x
    order, s, t = pair
    faces = front[order // 3]
    idx = np.where(faces[:, 0], order[:, 0], order[:, 1])[faces[:, 0] != faces[:, 1]]
    if len(idx) < 8:
        return None
    # Front triangles wind counterclockwise, so their right normals point out.
    A, B = projected[s[idx]], projected[t[idx]]
    ids = cKDTree((A + B) * 0.5).query(xy, k=8)[1]
    d = B[ids] - A[ids]
    rel = xy[:, None] - A[ids]
    length = np.maximum((d * d).sum(2), 1e-10)
    blend = np.clip((d * rel).sum(2) / length, 0, 1)
    delta = rel - d * blend[:, :, None]
    outward = np.stack([d[:, :, 1], -d[:, :, 0]], axis=2) / np.sqrt(length[:, :, None])
    dist = np.linalg.norm(delta, axis=2)
    valid = ((delta * outward).sum(2) * sign[:, None] >= -0.00001) & (length > 0.0001)
    dist[~valid] = np.inf
    k = dist.argmin(1)
    rows = np.arange(len(j))
    ok = dist[rows, k] < 1.4
    ids = idx[ids[rows, k]][ok]
    direction = outward[rows, k][ok]
    shift = (dist[rows, k][ok] + 0.04) * sign[ok]
    return np.c_[s[ids], t[ids]], blend[rows, k][ok], direction @ view.R[:2], shift


def errors(m, vs):
    return [np.isfinite(m.render(v.name, len(v.mask))[0]) ^ v.mask for v in vs]


def project(m, vs, steps=2, passes=8):
    n = len(vs[0].mask)
    m = Mesh(m.vertices.astype("f").astype(float), m.faces)
    start = m.vertices * (n / 2)
    f = m.faces.astype(np.int64)
    pair = pairs(f)
    before = errors(m, vs)
    K = diffusion(start, f)
    obj = m
    wrong = before
    for _ in range(steps):
        v = obj.vertices * (n / 2)
        hits = [
            match(v, f, pair, view, miss) for view, miss in zip(vs, wrong) if miss.any()
        ]
        hits = [item for item in hits if item is not None]
        if not hits:
            break
        ids, t, d, dist = map(np.concatenate, zip(*hits))
        if not len(ids):
            break
        weights = np.c_[1 - t, t]
        accum = np.zeros((len(v), 4))
        for k in range(2):
            np.add.at(
                accum,
                ids[:, k],
                np.c_[d * dist[:, None], np.ones(len(d))] * weights[:, k, None],
            )
        for _ in range(passes):
            accum = K @ accum
        offset = accum[:, :3] / (accum[:, 3:] + 0.018)
        x = v + 1.1 * offset
        delta = x - start
        delta /= np.maximum(1, np.linalg.norm(delta, axis=1, keepdims=True) / 1.2)
        x = preserve(start, start + delta, f, np.linalg.norm(delta, axis=1) > 1e-6)
        x, _ = guard(m.vertices, x * (2 / n), f)
        obj = Mesh(x, f)
        wrong = errors(obj, vs)
    return obj


def joint(m, vs, steps=3, passes=3):
    from scipy.optimize import minimize

    from ..fusion.clay_grid import variation
    from ..fusion.clay_math import grad
    from ..fusion.sweep import illumination
    from ..refinement.detail import diffuse

    n = len(vs[0].mask)
    f = m.faces
    v0 = m.vertices * n / 2
    K = diffusion(v0, f)
    pair = pairs(f)
    prior = variation(v0, f, 60)
    light_data, _, light = illumination(m, vs)
    data = [(*row, *light) for row in light_data]
    obj = m
    active = []
    for _ in range(steps):
        v = obj.vertices * n / 2
        wrong = errors(obj, vs)
        hits = [
            match(v, f, pair, view, miss) for view, miss in zip(vs, wrong) if miss.any()
        ]
        hits = [item for item in hits if item is not None]
        if not hits:
            break
        ids, t, d, dist = map(np.concatenate, zip(*hits))
        weights = np.c_[1 - t, t]
        gradrow = weights[:, :, None] * d[:, None, :] * np.sign(dist)[:, None, None]
        # Keep inequalities from earlier iterations so corrected edges stay put.
        active.append((ids, gradrow, abs(dist) + ((v - v0)[ids] * gradrow).sum((1, 2))))
        ids, gradrow, target = map(np.concatenate, zip(*active))
        strength = 15000

        def objective(y):
            offset = diffuse(K, y.reshape(-1, 3), passes)
            value, g, _ = grad(v + offset, f, data, clip=5, normal_prior=prior)
            delta = (v - v0) + offset
            residual = np.maximum(0, target - (delta[ids] * gradrow).sum((1, 2)))
            np.add.at(
                g,
                ids.ravel(),
                (-strength * gradrow * residual[:, None, None]).reshape(-1, 3),
            )
            total = value + 35 * (y * y).sum() + 0.5 * strength * residual @ residual
            return total, diffuse(K.T, g, passes).ravel() + 70 * y

        result = minimize(
            objective,
            np.zeros(v.size),
            jac=True,
            method="L-BFGS-B",
            options=dict(maxiter=12, maxls=6, maxcor=5),
        )
        if not np.isfinite(result.x).all():
            raise ValueError("Unstable contour optimization")
        delta = diffuse(K, result.x.reshape(-1, 3), passes)
        x = preserve(v0, v + delta, f, np.ones(len(v), bool))
        obj = Mesh(guard(m.vertices, x * 2 / n, f)[0], f)
    return obj


def lock(m, b, vs, passes=3):
    n = len(vs[0].mask)
    f = m.faces
    start = m.vertices * n / 2
    K = diffusion(start, f)
    old = errors(m, vs)
    target = b.vertices * n / 2
    for _ in range(6):
        wrong = errors(b, vs)
        nodes = np.zeros(len(start))
        for v, a, c in zip(vs, old, wrong):
            y, x = np.where(c & ~a)
            if not len(x):
                continue
            mid = (n - 1) / 2
            xy = np.c_[x - mid, mid - y]
            p = target @ v.R[:2].T
            nearby = cKDTree(p).query_ball_point(xy, r=2)
            nodes[np.concatenate(nearby).astype(int)] = 1
        if not nodes.any():
            break
        # Restore any formerly correct ray and taper displacement along the mesh.
        for k in range(passes):
            nodes = np.maximum(nodes, K @ nodes)
        delta = (target - start) * (1 - nodes)[:, None]
        target = start + delta
        b = Mesh((target * (2 / n)).astype("f").astype(float), f)
    return b


def refine(m, vs):
    from ..fusion.clay import measure
    from ..fusion.clay_math import fragments

    if m.colors is not None or len(vs) != 5:
        raise ValueError("Expected five unpainted clay views")
    m = Mesh(m.vertices.astype("f").astype(float), m.faces.astype(np.int64))
    n = len(vs[0].mask)
    f = m.faces
    old = errors(m, vs)
    count = sum(int(a.sum()) for a in old)
    if count < max(10, n * 0.1) or count > n * 8:
        raise ValueError("Outside contour refinement range")
    b = joint(m, vs)
    c = project(b, vs)
    # Damp unsupported motion beyond visible triangles.
    seen = np.zeros(len(m.vertices))
    for view in vs:
        faces = fragments(m.vertices @ view.R.T * (n / 2), f, n)[0]
        seen[f[faces[faces >= 0]]] = 1
    K = diffusion(m.vertices * n / 2, f)
    for _ in range(4):
        seen = K @ seen
    target = m.vertices + (c.vertices - m.vertices) * np.minimum(1, 1.5 * seen[:, None])
    c = Mesh(target.astype("f").astype(float), f)
    b = lock(m, c, vs, 12)
    move = np.linalg.norm(b.vertices - m.vertices, axis=1) * n / 2
    if not np.isfinite(move).all() or move.max() > 2:
        raise ValueError("Excessive vertex displacement")
    x = preserve(m.vertices, b.vertices, f, move > 0)
    x, info = guard(m.vertices, x, f)
    b = Mesh(x, f)

    def area(v):
        a, b, c = v[f.T]
        return np.cross(b - a, c - a)

    normal = area(m.vertices)
    if np.any((normal * area(b.vertices)).sum(1) < 0.1 * (normal * normal).sum(1)):
        raise ValueError("Unstable projected faces")
    new = errors(b, vs)
    if any((c & ~a).any() for a, c in zip(old, new)):
        raise ValueError("Introduced silhouette error")
    if sum(c.sum() for c in new) > 0.75 * count:
        raise ValueError("Small mask gain")
    before, after = measure(m, vs), measure(b, vs)
    if not after < before:
        raise ValueError("Insufficient shading gain")
    return b, dict(
        selected=True,
        mask_before=[int(a.sum()) for a in old],
        mask_after=[int(a.sum()) for a in new],
        photo_before=before,
        photo_after=after,
        max_shift=float(np.linalg.norm(x - m.vertices, axis=1).max() * n / 2),
        surface=info,
    )
