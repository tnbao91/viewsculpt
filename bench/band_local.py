"""Attenuate corrections around sliver triangles without reducing all offsets."""

import igl
import numpy as np
from band_unseen import Mesh, distances, dst, model, probes
from fair_build import View, inner, names, ref, source
from inner_normals import interpolate
from scipy.sparse import csr_matrix, diags


def attenuation(m, d, margin):
    f = m.faces

    def cross(x):
        a, b, c = x[f.T]
        return np.cross(b - a, c - a)

    n = cross(m.vertices)
    risk = (n * cross(m.vertices + d)).sum(1) < margin * (n * n).sum(1)
    mask = np.zeros(len(d))
    mask[f[risk]] = 1
    i, j = f.ravel(), np.roll(f, 1, axis=1).ravel()
    W = csr_matrix((np.ones(len(i)), (i, j)), shape=(len(d),) * 2)
    W = diags(1 / np.maximum(1, W.sum(1).A1)) @ W
    for _ in range(3):
        mask = (mask + W @ mask > 0).astype(float)
    for _ in range(12):
        mask = 0.5 * (mask + W @ mask)
    return mask[:, None]


original = inner.displacement
for tag in ["cabinet", "staggered", "wide", "ridge", "planter"]:
    fresh = tag in ["cabinet", "planter"]
    o = model(tag) if fresh else ref(tag)
    m = Mesh.load(dst / f"{tag}-input.glb" if fresh else source(tag))
    vs = [View(k, None, np.isfinite(o.render(k, 192)[0])) for k in names]
    raw, span = original(m, vs, igl.AABB())
    p, s = probes(o, 72451, 120000)
    p = p[~s]
    N = interpolate(o, p)
    for margin, scale in [(0.25, 0.30), (0.25, 0.5), (0.5, 0.4)]:
        d = raw * (1 - scale * attenuation(m, raw, margin))
        inner.displacement = lambda *args: (d.copy(), span)
        try:
            b, info = inner.refine(m, vs)
        except ValueError as e:
            print(tag, margin, scale, e, flush=True)
            continue
        theta = np.degrees(np.arccos(np.clip((N * interpolate(b, p)).sum(1), -1, 1)))
        print(
            tag,
            margin,
            scale,
            round(distances(b, p).mean(), 5),
            round(theta.mean(), 3),
            sum(theta > 30),
            flush=True,
        )
        if tag == "cabinet":
            b.save(dst / f"local-{margin}-{scale}.glb")
inner.displacement = original
