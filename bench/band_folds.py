"""Estimate how much of the new surface folding comes from the orientation limit."""

import igl
import numpy as np
from band_unseen import Mesh, distances, dst, model, probes
from fair_build import View, inner, names, ref, source
from fair_energy import fair
from inner_normals import interpolate

original = inner.displacement
for tag in ["cabinet", "staggered", "wide", "ridge"]:
    o = model(tag) if tag == "cabinet" else ref(tag)
    m = Mesh.load(dst / "cabinet-input.glb" if tag == "cabinet" else source(tag))
    vs = [View(k, None, np.isfinite(o.render(k, 192)[0])) for k in names]
    raw, span = original(m, vs, igl.AABB())
    p, s = probes(o, 72451, 120000)
    p = p[~s]
    N = interpolate(o, p)
    for scale, steps in [(1, 0), (0.75, 0), (0.5, 0), (1, 15), (1, 40), (0.8, 40)]:
        d = raw * scale
        if steps:
            d = fair(m, d, steps, 0.6, 1)
        inner.displacement = lambda *args: (d.copy(), span)
        try:
            limited = inner.limit(m, d.copy())
            hit = np.sum(np.linalg.norm(limited - m.vertices - d, axis=1) > 1e-7)
            b, info = inner.refine(m, vs)
        except ValueError as e:
            print(tag, scale, steps, e, flush=True)
            continue
        theta = np.degrees(np.arccos(np.clip((N * interpolate(b, p)).sum(1), -1, 1)))
        print(
            tag,
            scale,
            steps,
            hit,
            info["local_retries"],
            round(distances(b, p).mean(), 5),
            round(theta.mean(), 3),
            sum(theta > 30),
            flush=True,
        )
        if tag == "cabinet":
            b.save(dst / f"probe-{scale}-{steps}.glb")
inner.displacement = original
