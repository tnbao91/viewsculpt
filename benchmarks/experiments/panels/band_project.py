"""Test signed-area projections before the hard orientation check."""

import sys

import numpy as np
from band_probe import (
    Mesh,
    View,
    band,
    distances,
    inner,
    interpolate,
    names,
    probes,
    ref,
    smooth,
    source,
)

original = inner.limit


def project(m, d):
    v = m.vertices
    moving = np.linalg.norm(d, axis=1) > 1e-8
    f = m.faces[moving[m.faces].any(1)]
    a, b, c = v[f.T]
    n = np.cross(b - a, c - a)
    thresh = 0.31 * (n * n).sum(1)
    x = v + d
    for _ in range(40):
        a, b, c = x[f.T]
        err = thresh - (np.cross(b - a, c - a) * n).sum(1)
        bad = err > 0
        if not bad.any():
            break
        tri = f[bad]
        pts = x[tri]
        grad = np.cross(
            np.roll(pts, -1, axis=1) - np.roll(pts, 1, axis=1), n[bad, None]
        )
        grad *= moving[tri, None]
        adjust = (
            grad
            * (err[bad] / np.maximum((grad * grad).sum((1, 2)), 1e-24))[:, None, None]
        )
        nodes, inv, count = np.unique(
            tri.ravel(), return_inverse=True, return_counts=True
        )
        step = np.zeros_like(x[nodes])
        np.add.at(step, inv, adjust.reshape(-1, 3))
        x[nodes] += step / count[:, None]
    return original(m, x - v)


def run(tag):
    o = ref(tag)
    vs = [View(k, None, np.isfinite(o.render(k, 192)[0])) for k in names]
    m = Mesh.load(source(tag))
    p, s = probes(o, 3571, 70000)
    p = p[~s]
    N = interpolate(o, p)
    for label, fn in [
        ("project", smooth),
        ("restore", band),
        ("boost", lambda m, d: band(m, d, 1.6)),
    ]:
        inner.regularize = fn
        try:
            b, info = inner.refine(m, vs)
            e = np.degrees(np.arccos(np.clip((N * interpolate(b, p)).sum(1), -1, 1)))
            print(
                tag,
                label,
                *np.round([distances(b, p).mean(), e.mean(), np.percentile(e, 95)], 6),
                info["local_retries"],
                flush=True,
            )
        except ValueError as exc:
            print(tag, label, exc, file=sys.stderr)


if __name__ == "__main__":
    inner.limit = project
    for tag in sys.argv[1:]:
        run(tag)
