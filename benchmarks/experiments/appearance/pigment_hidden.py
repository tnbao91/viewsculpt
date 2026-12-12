"""Check whether hidden surfaces alone account for the excess at supports."""

import sys

import numpy as np
from body_probe import grid
from detail_distance import errors
from pigment_cases import Mesh, names, out, review, samples, shape, verify
from pigment_legs import parts
from scipy import ndimage as nd

from viewsculpt.detail import diffuse, diffusion
from viewsculpt.images import ROT
from viewsculpt.mesh import normals
from viewsculpt.surface import guard


def proposal(m, step):
    v = m.vertices * 96
    n = normals(v, m.faces)
    exposure = np.zeros(len(n))
    for k in names:
        z, _ = m.render(k, 192)
        a, b, c = (v @ ROT[k].T).T
        u = np.array([95.5 - b, 95.5 + a])
        front = nd.map_coordinates(np.where(np.isfinite(z), z, -300), u, order=1)
        weight = np.clip((n @ ROT[k][2]) / 0.4, 0, 1) * np.clip(
            1 - (front - c) / 2, 0, 1
        )
        exposure = np.maximum(exposure, weight)
    kernel = diffusion(v, m.faces)
    offset = diffuse(kernel, -n * (1 - exposure[:, None]), 8)
    obj, stats = guard(m.vertices, (v + offset * step) / 96, m.faces)
    return Mesh(obj, m.faces), stats["changed"]


for tag in sys.argv[1:]:
    m = Mesh.load(out / f"pigment-{tag}.glb")
    ref = shape(tag)
    refs = dict(samples(ref))
    for step in [0, 1, 2]:
        q, changes = proposal(m, step)
        verify(q, None)
        s = review(q, refs)
        d = np.r_[errors(q, ref), errors(ref, q)]
        print(tag, step, changes, np.round(s, 4), np.round(d.mean(), 4), flush=True)
        if tag == "spot":
            a, b = [grid(o, 192, 149, 173) for o in (ref, q)]
            print(
                "sections",
                np.round((a & b).sum() / (a | b).sum(), 4),
                [len(parts(v)) for v in b[:6]],
                flush=True,
            )
