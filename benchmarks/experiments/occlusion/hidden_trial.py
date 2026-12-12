"""Check whether only smoothing surfaces hidden from every input helps generalization."""

import sys

import numpy as np
from freeform import Mesh, reference, review, samples
from hermite_cases import fixture, out
from scipy.sparse import csr_matrix, diags
from transfer_review import names

from viewsculpt.mesh import normals, raster, rotation


def relax(m, steps):
    v = m.vertices * 96
    f = m.faces
    N = normals(v, f)
    seen = np.zeros(len(v))
    for k in names:
        R = rotation(k)
        p = v @ R.T
        z, _ = raster(p, f, N, 192)
        x, y, d = p.T
        for u in (np.floor, np.ceil):
            for w in (np.floor, np.ceil):
                dep = z[
                    w(95.5 - y).astype(int).clip(0, 191),
                    u(95.5 + x).astype(int).clip(0, 191),
                ]
                seen = np.maximum(seen, np.clip(2 - abs(dep - d), 0, 1))
    i, j = f.ravel(), np.roll(f, 1, axis=1).ravel()
    W = csr_matrix((np.ones(len(i)), (i, j)), shape=(len(v), len(v)))
    W = diags(1 / np.maximum(1, W.sum(1).A1)) @ W
    a = 1 - seen
    for _ in range(3):
        a = np.minimum(a, W @ a)
    x = v.copy()
    for _ in range(abs(steps)):
        delta = W @ x - x
        if steps < 0:
            delta = delta - 0.85 * (W @ delta)
        x += (0.4 if steps < 0 else 0.6) * a[:, None] * delta

    def crosses(x):
        p, q, r = x[f.T]
        return np.cross(q - p, r - p)

    if steps < 0:
        base = crosses(v)
        for _ in range(16):
            bad = (base * crosses(x)).sum(1) < 0.3 * (base * base).sum(1)
            if not bad.any():
                break
            ids = np.unique(f[bad])
            x[ids] = (v[ids] + x[ids]) * 0.5
    flips = ((crosses(v) * crosses(x)).sum(1) <= 0).sum()
    return Mesh(x / 96, f), flips


if __name__ == "__main__":
    for tag in sys.argv[1:]:
        obj = fixture(tag) if tag in ("flat", "lean", "pig") else reference(tag)
        refs = dict(samples(obj))
        m = Mesh.load(out / f"hermite-{tag}.glb")
        for step in (0, 8, 28, -8, -28):
            b, flips = relax(m, step)
            path = out.parent / f"hidden/{tag}-{step}.glb"
            b.save(path)
            b = Mesh.load(path)
            miss = sum(
                (np.isfinite(refs[k][0]) != np.isfinite(b.render(k, 192)[0])).sum()
                for k in names
            )
            print(tag, step, flips, miss, review(b, refs)[:3].round(6), flush=True)
