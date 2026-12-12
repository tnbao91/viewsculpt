"""Fit a closed tube from multiview silhouette support."""

import numpy as np
from scipy import ndimage as nd
from scipy.spatial import cKDTree
from skimage.morphology import skeletonize

from viewsculpt import Mesh
from viewsculpt.images import unit


def basis(a, h):
    return np.stack(
        [np.ones_like(a)]
        + [fn(a * i) for i in range(1, h + 1) for fn in (np.sin, np.cos)],
        1,
    )


def seeds(views):
    n = len(views[0].mask)
    maps = {v.name: v.mask for v in views}
    masks = [maps[k] for k in ["front", "left", "top"]]
    ds = [nd.distance_transform_edt(m) for m in masks]
    radii = np.concatenate([d[skeletonize(m)] for d, m in zip(ds, masks, strict=True)])
    radius = np.median(radii)
    # Shift coordinate axes to (y,x,z) and intersect the three eroded projections.
    limit = radius * 0.79
    front, left, top = [d >= limit for d in ds]
    y, x, z = np.where(front[:, :, None] & left[:, None, :] & top.T[None, :, :])
    pts = (np.column_stack([x, y, z]) - (n - 1) / 2) * [1, -1, 1]
    if len(pts) < 40:
        raise ValueError("sparse")
    c = np.mean(pts, axis=0)
    _, _, r = np.linalg.svd(pts - c, full_matrices=False)
    q = (pts - c) @ r.T
    a = np.arctan2(q[:, 1], q[:, 0])
    count = 64
    angles = np.arange(count) * 2 * np.pi / count
    index = np.rint(a * count / (2 * np.pi)).astype(int) % count
    good = np.unique(index)
    if len(good) < 0.8 * count:
        raise ValueError("gap")
    points = np.array([np.median(pts[index == i], axis=0) for i in good])
    return angles[good], points, radius, r[2]


def edges(mask):
    samples = []
    for axis in [0, 1]:
        coords = np.column_stack(np.where(np.diff(mask, axis=axis))).astype(float)
        coords[:, axis] += 0.5
        samples.append((coords[:, ::-1] - (len(mask) - 1) / 2) * [1, -1])
    return np.vstack(samples)


def optimize(views, angles, points, radius, h):
    coeff = np.linalg.lstsq(basis(angles, h), points, rcond=None)[0]
    t = np.arange(1024) * (2 * np.pi / 1024)
    b = basis(t, h)
    data = [
        (v.R[:2], edges(v.mask)) for v in views if v.name in ("front", "top", "left")
    ]
    for _ in range(16):
        positions = b @ coeff
        rows = []
        for R, s in data:
            p = positions @ R.T
            d, i = cKDTree(p).query(s)
            g = unit(p[i] - s) @ R
            jac = (b[i, :, None] * g[:, None, :]).reshape(len(i), -1)
            rows.append(np.c_[jac, -np.ones(len(i)), radius - d])
        A = np.vstack(rows)
        A *= np.minimum(1, 1 / np.maximum(abs(A[:, -1:]), 1e-8)) ** 0.5
        gram = A.T @ A
        reg = np.r_[np.repeat(np.arange(2 * h + 1)[1:] // 2, 3), 0, 0, 0, 0] ** 2
        step = np.linalg.solve(gram[:-1, :-1] + np.diag(1 + reg), gram[:-1, -1])
        coeff += step[:-1].reshape(-1, 3)
        radius += step[-1]
        if np.max(abs(step)) < 0.0005:
            break
    return coeff, radius, np.mean(abs(A[:, -1]))


def tube(views, h=5):
    n = len(views[0].mask)
    a, pts, r, axis = seeds(views)
    coeff, radius, error = optimize(views, a, pts, r, h)
    nu, nv = 256, 64
    path = basis(np.arange(nu) * 2 * np.pi / nu, h) @ coeff
    tangent = unit(np.roll(path, -1, 0) - np.roll(path, 1, 0))
    x = unit(np.cross(axis, tangent))
    y = np.cross(tangent, x)
    theta = np.arange(nv) * 2 * np.pi / nv
    v = path[:, None, :] + radius * (
        np.cos(theta)[None, :, None] * x[:, None, :]
        + np.sin(theta)[None, :, None] * y[:, None, :]
    )
    i = np.arange(nu * nv).reshape(nu, nv)
    j, k = np.roll(i, -1, axis=1), np.roll(i, -1, axis=0)
    l2 = np.roll(k, -1, axis=1)
    f = np.array([[i, j, k], [k, j, l2]]).transpose(0, 2, 3, 1).reshape(-1, 3)
    return Mesh(v.reshape(-1, 3) * 2 / n, f), dict(seed=r, radius=radius, error=error)


if __name__ == "__main__":
    from tube_cases import pics, plot, ref, review, samples, tags, verify

    from viewsculpt import prepare

    for tag in tags:
        obj = ref(tag)
        vs = prepare(pics(obj), 192, aligned=True)
        refs = dict(samples(obj))
        for h in [2, 5, 8]:
            try:
                m, r = tube(vs, h)
                print(
                    tag,
                    h,
                    np.round(list(r.values()), 4),
                    verify(m, None)["euler"],
                    review(m, refs).round(4),
                    flush=True,
                )
                if h == 5:
                    plot(
                        "tubes/fit-" + tag + ".png",
                        {"Original": obj, "Fit": m},
                        ["front", "left", "top", 37, -45],
                        True,
                    )
            except ValueError as e:
                print(tag, h, e, flush=True)
