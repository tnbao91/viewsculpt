"""Experimental local freeze at an input depth conflict. No reference geometry during correction."""

import sys

import igl
import numpy as np
from freeform import review
from hidden_review import Mesh, distances, names, probes, root, samples, target, verify
from scipy.spatial import cKDTree

from viewsculpt import inner
from viewsculpt.images import View


def local(m, vs):
    d, method = inner.displacement(m, vs, igl.AABB())
    n = len(vs[0].mask)
    mid = (n - 1) * 0.5
    for i in range(4):
        b = Mesh(inner.limit(m, d), m.faces)
        held = np.ones(len(m.vertices))
        for v in vs:
            a = m.render(v.name, n)[0]
            z = b.render(v.name, n)[0]
            miss = np.isfinite(a) != np.isfinite(z)
            issue = miss | (
                abs(np.where(np.isfinite(a), a, 0) - np.where(np.isfinite(z), z, 0))
                > 0.03
            )
            if not issue.any():
                continue
            y, x = np.where(issue)
            tree = cKDTree(np.stack([x - mid, mid - y], 1))
            dist = tree.query(m.vertices @ v.R[:2].T * n / 2)[0]
            held = np.minimum(held, np.clip((dist - 2 - i) / 3, 0, 1))
        if held.min() == 1:
            break
        d *= held[:, None]
    previous = inner.displacement
    try:
        inner.displacement = lambda *args: (d, method)
        return inner.refine(m, vs)
    finally:
        inner.displacement = previous


for tag in sys.argv[1:]:
    obj = target(tag)
    refs = dict(samples(obj))
    vs = [View(k, None, np.isfinite(refs[k][0])) for k in names]
    a = Mesh.load(root / f"{tag}-0.glb")
    b, info = local(a, vs)
    path = root.parent / f"inner/{tag}-local.glb"
    b.save(path)
    b = Mesh.load(path)
    print(tag, info, verify(b, None), flush=True)
    for seed in (1729, 8047):
        p, s = probes(obj, seed)
        for mesh in (a, b):
            d = distances(mesh, p[~s])
            print(
                seed,
                d.mean(),
                np.percentile(d, 95),
                review(mesh, refs)[:3].round(6),
                flush=True,
            )
