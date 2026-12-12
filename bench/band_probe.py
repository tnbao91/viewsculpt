"""Ablate contour protection and diffusion using frozen audit.30 and audit.32."""

import importlib.util
import sys

import numpy as np
from fair_build import Mesh, View, inner, names, prior, ref, root, source
from hidden_score import distances, probes
from inner_normals import interpolate
from scipy.sparse import csr_matrix, diags

base = root.parent
spec = importlib.util.spec_from_file_location(
    "viewsculpt.oldinner", base / "local/final/isolate/viewsculpt/inner.py"
)
old = importlib.util.module_from_spec(spec)
spec.loader.exec_module(old)
smooth = inner.regularize
gap = inner.protect_widths


def band(m, d, amount=1):
    b = smooth(m, d)
    idx = np.flatnonzero(np.linalg.norm(d, axis=1) > 1e-8)
    i, j = m.faces.ravel(), np.roll(m.faces, 1, axis=1).ravel()
    W = csr_matrix((np.ones(len(i)), (i, j)), shape=(len(d),) * 2)[idx][:, idx]
    W = diags(1 / np.maximum(1, W.sum(1).A1)) @ W
    a = (d - b)[idx]
    for _ in range(12):
        a = 0.5 * (a + W @ a)
    b[idx] += amount * a
    return b


def run(tag):
    o = ref(tag)
    vs = [View(k, None, np.isfinite(o.render(k, 192)[0])) for k in names]
    m = Mesh.load(source(tag))
    p, s = probes(o, 3571, 70000)
    p = p[~s]
    N = interpolate(o, p)

    def score(label, b):
        e = np.degrees(np.arccos(np.clip((N * interpolate(b, p)).sum(1), -1, 1)))
        print(
            tag,
            label,
            *np.round([distances(b, p).mean(), e.mean(), np.percentile(e, 95)], 6),
            flush=True,
        )

    score("a30", Mesh.load(prior(tag)))
    score("a32", Mesh.load(base / f"sections/release/{tag}.glb"))
    for label, protect, fn in [
        ("gap", gap, lambda m, d: d),
        ("smooth", old.protect_widths, smooth),
        ("band", gap, band),
        ("extra", gap, lambda m, d: band(m, d, 1.6)),
    ]:
        inner.regularize = fn
        inner.protect_widths = protect
        try:
            b, _ = inner.refine(m, vs)
            score(label, b)
        except ValueError as exc:
            print(tag, label, exc, file=sys.stderr)


if __name__ == "__main__":
    for tag in sys.argv[1:]:
        run(tag)
