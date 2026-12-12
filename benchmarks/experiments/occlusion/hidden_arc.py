import sys

import igl
import numpy as np
from freeform import review, samples
from hidden_fill import masks
from hidden_score import Mesh, distances, root, truth, visible
from scipy.ndimage import gaussian_filter1d
from scipy.sparse import csr_matrix, diags

from viewsculpt.arches import detect, runs, slices
from viewsculpt.images import View


def recover(m, vs, method):
    n = len(vs[0].mask)
    mid = (n - 1) / 2
    bottom, top, r = detect(vs)
    data, split = slices(m, vs, bottom, top, r)
    rows = np.array(list(data))
    table = gaussian_filter1d(np.stack(list(data.values()))[:, :, :4], 1, axis=0)
    masks = {v.name: v.mask for v in vs}
    if method == "span":
        for h, j in enumerate(rows):
            if top <= j <= bottom:
                a, b = [runs(masks[k][j]) for k in ("front", "left")]
                if len(a) == len(b) == 2:
                    table[h, :, 0] = np.repeat(a.mean(1) - 0.5, 2)
                    table[h, :, 1] = np.tile(b.mean(1) - 0.5, 2)
        table = gaussian_filter1d(table, 1, axis=0)
    v = m.vertices * n / 2
    f = m.faces
    y = mid - v[:, 1]
    xz = v[:, [0, 2]] + mid
    ids = np.flatnonzero((y >= top - 7) & (y < bottom - 1))
    delta = np.zeros_like(v)
    tree = igl.AABB()
    tree.init(v, f)
    for k, part in enumerate(table.transpose(1, 2, 0)):
        idx = ids[
            ((xz[ids, 0] >= split[0]) == (k // 2 == 1))
            & ((xz[ids, 1] >= split[1]) == (k % 2 == 1))
        ]
        p = np.column_stack([np.interp(y[idx], rows, s) for s in part])
        u = xz[idx] - p[:, :2]
        rad = np.linalg.norm(u, axis=1)
        inward = (u / p[:, 2:]) * [1 - 2 * (k // 2), 1 - 2 * (k % 2)]
        w = (
            np.clip((inward.min(1) + 0.1) * 3, 0, 1)
            * np.clip((y[idx] - top + 7) / 7, 0, 1)
            * np.clip((bottom - y[idx] - 1) / 5, 0, 1)
        )
        w *= np.clip((2 - np.linalg.norm(u / p[:, 2:], axis=1)) * 2, 0, 1)
        center = v[idx].copy()
        center[:, [0, 2]] = p[:, :2] - mid
        direction = (center - v[idx]) / np.maximum(rad[:, None], 0.01)
        hit = tree.intersect_ray_first(v, f, center, direction)[1]
        excess = np.nan_to_num(rad - hit, nan=0)
        delta[idx] = direction * (w * np.clip(excess, 0, 3))[:, None]
    a, b = f.ravel(), np.roll(f, 1, axis=1).ravel()
    W = csr_matrix((np.ones(len(a)), (a, b)), shape=(len(v), len(v)))
    W = diags(1 / np.maximum(1, W.sum(1).A1)) @ W
    for j in range(4):
        delta = 0.5 * (delta + W @ delta)
    faces = f[np.any(np.linalg.norm(delta[f], axis=2) > 0, axis=1)]
    seen = visible(m, m.vertices[faces].mean(1))
    free = np.ones(len(v))
    free[faces[seen]] = 0
    for j in range(3):
        free = np.minimum(free, W @ free)
    return delta * free[:, None] * 2 / n


def safe(m, d):
    v = m.vertices
    f = m.faces

    def cross(x):
        a, b, c = x[f.T]
        return np.cross(b - a, c - a)

    N = cross(v)
    for j in range(30):
        bad = (N * cross(v + d)).sum(1) < 0.25 * (N * N).sum(1)
        if not bad.any():
            break
        d[np.unique(f[bad])] *= 0.5
    return Mesh(v + d, f, m.colors)


if __name__ == "__main__":
    for tag in sys.argv[1:]:
        ref = truth(tag)
        refs = dict(samples(ref))
        vs = [
            View(k, np.zeros((192, 192, 3)), np.isfinite(refs[k][0]))
            for k in ["front", "left", "right", "back", "top"]
        ]
        probe = np.load(root / f"{tag}.npz")
        p, s = probe["p"], probe["s"]
        m = Mesh.load(root / f"{tag}-0.glb")
        before = masks(m)
        for method in ["base", "ellipse", "span"]:
            b = m if method == "base" else safe(m, recover(m, vs, method))
            d = distances(b, p)
            print(
                tag,
                method,
                (before != masks(b)).sum(),
                np.round([d[s].mean(), d[~s].mean(), np.percentile(d[~s], 95)], 5),
                review(b, refs)[:3].round(5),
                flush=True,
            )
