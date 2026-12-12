"""Evaluate geometry or displacement diffusion on frozen mesh proposals."""

import sys

import numpy as np
from hidden_review import Mesh, baseline, names, target
from hidden_score import distances, probes
from inner_normals import interpolate
from scipy.sparse import csr_matrix, diags

from viewsculpt import inner
from viewsculpt.images import View


def fair(m, d, steps, beta, amount):
    i, j = m.faces.ravel(), np.roll(m.faces, 1, axis=1).ravel()
    weights = 1 / np.maximum(
        1e-6, np.linalg.norm(m.vertices[i] - m.vertices[j], axis=1)
    )
    W = csr_matrix((weights, (i, j)), shape=(len(d),) * 2)
    W = diags(1 / np.maximum(W.sum(1).A1, 1.0e-8)) @ W
    idx = np.flatnonzero(np.linalg.norm(d, axis=1) > 1.0e-8)
    z = d + amount * m.vertices
    for _ in range(steps):
        t = W @ z - z
        z[idx] += 0.42 * (t - beta * (W @ t))[idx]
    out = d.copy()
    out[idx] = z[idx] - amount * m.vertices[idx]
    if steps:
        # Rescale displacement energy over the movable surface.
        ratio = np.sqrt((d * d).sum() / (out * out).sum())
        out *= np.clip(ratio, 1.0, 1.4)
    return out


def run(tag):
    obj = target(tag)
    vs = [View(k, None, np.isfinite(obj.render(k, 192)[0])) for k in names]
    m = Mesh.load(baseline(tag))
    p, s = probes(obj, 3571, 70000)
    p = p[~s]
    N = interpolate(obj, p)

    def show(label, b):
        d = distances(b, p)
        angles = np.degrees(np.arccos(np.clip((N * interpolate(b, p)).sum(1), -1, 1)))
        print(
            tag,
            label,
            np.round(
                [
                    d.mean(),
                    np.percentile(d, 95),
                    angles.mean(),
                    np.percentile(angles, 95),
                    (angles > 45).mean(),
                ],
                5,
            ),
            flush=True,
        )

    import igl

    raw = inner.displacement(m, vs, igl.AABB())
    old = inner.displacement
    try:
        show("start", m)
        for args in [
            (0, 0, 0),
            (12, 0, 0),
            (20, 0.6, 0.2),
            (12, 0.85, 0.6),
            (16, 0.55, 0),
        ]:
            d = fair(m, raw[0], *args)
            inner.displacement = lambda *a: (d, raw[1])
            try:
                b, report = inner.refine(m, vs)
            except ValueError as exc:
                print(tag, args, exc, flush=True)
                continue
            show(str(args), b)
    finally:
        inner.displacement = old


if __name__ == "__main__":
    for tag in sys.argv[1:]:
        run(tag)
