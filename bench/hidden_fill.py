"""Biharmonic completion in occluded regions, freezing observed vertices."""

import sys

import igl
import numpy as np
from hidden_score import Mesh, distances, root, visible
from scipy.sparse import diags
from scipy.sparse.linalg import spsolve
from transfer_review import names

from viewsculpt.mesh import raster, rotation


def system(m):
    v = m.vertices * 96
    f = m.faces
    # Centroids sample face interiors, avoiding ambiguity for rays from shared vertices.
    seen = visible(m, m.vertices[f].mean(1))
    locked = np.zeros(len(v), bool)
    locked[f[seen]] = True
    ids = np.flatnonzero(~locked)
    L = igl.cotmatrix(v, f).tocsr()
    areas = igl.massmatrix(v, f, igl.MASSMATRIX_TYPE_BARYCENTRIC).diagonal()
    C = L[:, ids]
    rows = np.unique(C.nonzero()[0])
    C = C[rows]
    A = C.T @ diags(1 / areas[rows])
    mat = A @ C
    rhs = -(A @ (L[rows] @ v))
    return ids, mat.tocsc(), rhs, areas[ids]


def fill(m, system, lam):
    ids, A, rhs, mass = system
    v = m.vertices * 96
    f = m.faces
    d = np.zeros_like(v)
    d[ids] = spsolve(A + diags(lam * mass), rhs)

    def cross(x):
        a, b, c = x[f.T]
        return np.cross(b - a, c - a)

    N = cross(v)
    for _ in range(24):
        bad = (N * cross(v + d)).sum(1) < 0.25 * (N * N).sum(1)
        if not bad.any():
            break
        d[np.unique(f[bad])] *= 0.5
    return Mesh((v + d) / 96, f, m.colors)


def masks(m):
    return np.array(
        [
            np.isfinite(
                raster(m.vertices @ rotation(k).T * 96, m.faces, m.vertices, 192)[0]
            )
            for k in names
        ]
    )


if __name__ == "__main__":
    for tag in sys.argv[1:]:
        probe = np.load(root / f"{tag}.npz")
        p, s = probe["p"], probe["s"]
        m = Mesh.load(root / f"{tag}-0.glb")
        eq = system(m)
        before = masks(m)
        for lam in [None, 1, 0.05, 0.001, 0]:
            b = m if lam is None else fill(m, eq, lam)
            d = distances(b, p)
            print(
                tag,
                len(eq[0]),
                lam,
                (before != masks(b)).sum(),
                np.round([d[s].mean(), d[~s].mean(), np.percentile(d[~s], 95)], 5),
                flush=True,
            )
