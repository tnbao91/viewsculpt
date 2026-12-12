"""Trial coordinate planes anchored by linear contour segments in two projections."""

import sys

import numpy as np
from arms72_data import Mesh, c, root

from viewsculpt.contour import errors, lock
from viewsculpt.grip import preserve
from viewsculpt.mesh import normals
from viewsculpt.surface import guard


def supported(views, ax, sign):
    # Long linear segments in two orthogonal silhouettes vote on a face.
    n = len(views[0].mask)
    found = {}
    for v in views:
        for j in (0, 1):
            if not v.R[j, ax]:
                continue
            direction = v.R[j, ax] * sign * (-1 if j == 1 else 1)
            other = np.argmax(abs(v.R[1 - j]))
            mask = v.mask if j == 0 else v.mask.T
            if direction < 0:
                mask = mask[:, ::-1]
            if v.R[1 - j, other] * (-1 if j == 0 else 1) < 0:
                mask = mask[::-1]
            edge = mask & ~np.pad(mask[:, 1:], ((0, 0), (0, 1)))
            for col in np.flatnonzero(edge.sum(0) >= 14):
                bounds = np.flatnonzero(
                    np.diff(np.r_[False, edge[:, col], False])
                ).reshape(-1, 2)
                for a, b in bounds:
                    if b - a >= 14:
                        found.setdefault((col + 1 - n / 2) * sign, {}).setdefault(
                            other, []
                        ).append((a - n / 2, b - n / 2))
    for pos, support in found.items():
        if len(support) == 2:
            yield pos, support


def planes(m, views):
    n = len(views[0].mask)
    v = m.vertices * (n / 2)
    f = m.faces
    g = normals(v, f)
    target = v.copy()
    info = []
    for ax in range(3):
        for sign in [-1, 1]:
            for pos, support in supported(views, ax, sign):
                dist = abs(v[:, ax] - pos)
                gate = np.ones(len(v))
                for k, spans in support.items():
                    inside = np.maximum.reduce(
                        [
                            np.minimum(v[:, k] - a, b - v[:, k])
                            for a, b in sorted(set(spans))
                        ]
                    )
                    gate = np.minimum(gate, np.clip(inside + 1, 0, 1))
                gate *= np.clip((4.5 - dist) / 2, 0, 1) * np.clip(
                    (sign * g[:, ax] - 0.48) * 3, 0, 1
                )
                if np.sum(gate) < 80:
                    continue
                info.append((ax, float(pos), int(gate.sum())))
                target[:, ax] += gate * (pos - v[:, ax])
    if not info:
        return m, []
    trial = preserve(v, target, f, np.any(v != target, axis=1))
    b = lock(m, Mesh(trial * 2 / n, f), views, passes=5)
    x, _ = guard(m.vertices, b.vertices, f)
    b = Mesh(x, f)
    if any((a & ~old).any() for a, old in zip(errors(b, views), errors(m, views))):
        return m, []
    return b, info


if __name__ == "__main__":
    c.score.root = root
    for t in sys.argv[1:]:
        d = root / t
        m = Mesh.load(d / "standard.glb")
        views = c.viewsculpt.prepare(c.images(t), 192, aligned=True)
        obj, info = planes(m, views)
        print(t, info, flush=True)
        if info:
            obj.save(d / "planes.glb")
            c.score.audit(t, "planes")
