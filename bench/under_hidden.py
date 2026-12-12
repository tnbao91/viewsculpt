"""Constrained fairing for portions of the mesh with few visible surface samples."""

import numpy as np
from body_mirror import ramp
from inverse import fragments
from lod_repair import fix
from scipy.sparse import coo_matrix, diags, eye
from scipy.sparse.linalg import spsolve

from viewsculpt import Mesh
from viewsculpt.mesh import normals


def coverage(m, views):
    n = 576
    v = m.vertices * 96
    f = m.faces
    hit = np.zeros((len(views), len(v)))
    a, b, c = v[f.T]
    area = np.linalg.norm(np.cross(b - a, c - a), axis=1) * 0.5
    scale = np.bincount(f.ravel(), np.repeat(area, 3), minlength=len(v)) * 3
    for j, view in enumerate(views):
        ids, bary, _ = fragments(3 * v @ view.R.T, f, n)
        ok = ids >= 0
        h = np.bincount(f[ids[ok]].ravel(), bary[ok].ravel(), minlength=len(v))
        hit[j] = np.minimum(1, h / np.maximum(0.1, scale))
    return hit.max(0)


def fair(m, vis, steps=24, limit=0.42, mode="filter", radius=25, alpha=0.5):
    f = m.faces
    v = m.vertices * 96
    n = normals(v, f)
    floor = v[:, 1].min()
    allowed = ramp((floor + radius - v[:, 1]) / 7) * ramp((0.15 - n[:, 1]) / 0.58)
    i = f.ravel()
    j = np.roll(f, 1, axis=1).ravel()
    adj = coo_matrix((np.ones(len(i)), (i, j)), shape=(len(v),) * 2).tocsr()
    mean = diags(1 / np.maximum(adj.sum(1).A1, 1)) @ adj
    L = eye(len(v), format="csr") - mean
    mask = allowed * ramp((limit - vis) / (0.85 * limit))
    if mode == "filter":
        w = v.copy()
        for _ in range(steps):
            for scale in [0.52, -0.34]:
                w -= scale * (L @ w)
        dv = mask[:, None] * (w - v)
    elif mode == "implicit":
        region = mask > 0
        K = L[:, region]
        out = spsolve(
            (K.T @ K + diags(1 / (steps * mask[region] ** 2))).tocsc(), -K.T @ (L @ v)
        )
        dv = np.zeros_like(v)
        dv[region] = out
    elif mode == "height":
        # Quadratic fit on XY-plane footprints, here x,z. Each target gets a
        # robust local fit independent of the irregular mesh sampling pattern.
        from scipy.spatial import cKDTree

        pts = v[:, [0, 2]]
        eligible = (allowed > 0.05) & (n[:, 1] < -0.12)
        index = np.flatnonzero(eligible)
        tree = cKDTree(pts[index])
        dv = np.zeros_like(v)
        for k in np.flatnonzero(mask > 0.01):
            ids = index[tree.query_ball_point(pts[k], steps)]
            ids = ids[abs(v[ids, 1] - v[k, 1]) < 4]
            if len(ids) < 9:
                continue
            x, z = (pts[ids] - pts[k]).T
            b = v[ids, 1] - v[k, 1]
            w = np.exp(-2 * (x * x + z * z) / steps**2) * (-n[ids, 1])
            A = np.stack([np.ones_like(x), x, z, x * x, x * z, z * z], axis=1)
            par = np.linalg.lstsq(A * w[:, None], b * w, rcond=1e-5)[0]
            dv[k, 1] = mask[k] * par[0]
    else:
        raise ValueError(mode)
    dv = alpha * dv + (1 - alpha) * n * (n * dv).sum(1, keepdims=True)

    def cross(p):
        a, b, c = p[f.T]
        return np.cross(b - a, c - a)

    ref = cross(v)
    for k in range(24):
        bad = (cross(v + dv) * ref).sum(1) < 0.12 * (ref**2).sum(1)
        if not bad.any():
            break
        dv[np.unique(f[bad])] *= 0.5 if k < 4 else 0
    else:
        raise ValueError("Flips")
    return fix(Mesh((v + dv) / 96, f))[0]


if __name__ == "__main__":
    from fusion_report import summarize
    from inverse import calibrate
    from lod_repair import validate
    from under_eval import bottom, dest, inputs, truth
    from under_select import stats

    from audit import plot

    m, views = inputs("otter")
    gt = truth("otter")
    vis = coverage(m, views)
    light = calibrate(m, views, True)[0][-2:]
    models = {"target": gt, "prior": m}
    for label, mode, steps, limit in [
        ("local", "height", 8, 0.62),
        ("wide", "height", 13, 0.8),
        ("taubin", "filter", 32, 0.68),
        ("biharmonic", "implicit", 36, 0.68),
        ("strong", "implicit", 96, 1.0),
    ]:
        q = fair(m, vis, steps, limit, mode)
        validate(q, 2)
        q.save(dest / ("otter-" + label + ".glb"))
        models[label] = q
    for name, q in models.items():
        if name == "target":
            continue
        r = stats(q, views, light)
        b = bottom(q, gt)
        g = summarize(q, gt)
        print(
            name,
            round(sum(r["loss"])),
            *[
                round(float(a), 4)
                for a in [
                    g["iou"],
                    g["depth_mae"],
                    g["normal_deg"],
                    b["base_z"],
                    b["base_angle"],
                    b["bottom_angle"],
                ]
            ],
            flush=True,
        )
    plot(
        "underside/hidden.png",
        {
            k: Mesh((v.vertices - [0, -0.7, 0.12]) * 1.84, v.faces)
            for k, v in models.items()
        },
        ["bottom", "front", 60],
    )
