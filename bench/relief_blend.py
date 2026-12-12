"""Preserve local protrusions where an analytic surface contradicts observed shading."""

import numpy as np
from body_mirror import ramp
from lod_repair import fix
from scipy import ndimage as nd
from scipy.sparse import coo_matrix

from viewsculpt import Mesh
from viewsculpt.images import unit


def blend(mesh, views, light, head):
    points = mesh.vertices * 96
    rel = (points - head[:3]) / head[3:]
    unitrel = unit(rel)
    target = head[:3] + unitrel * head[3:]
    normal = unit(unitrel / head[3:])
    delta = np.linalg.norm(target - points, axis=1)
    protect = ramp((delta - 1.6) / 2)
    for view in views:
        p = target @ view.R.T
        n = normal @ view.R.T
        img = view.rgb.mean(2)
        observed = nd.map_coordinates(img, [95.5 - p[:, 1], 95.5 + p[:, 0]], order=1)
        pred = np.maximum(*[n @ g[:3] + g[3] for g in light[view.name]])
        z = mesh.render(view.name, 192)[0]
        local = nd.map_coordinates(
            z, [95.5 - p[:, 1], 95.5 + p[:, 0]], order=0, cval=-1e4
        )
        # A visible mismatch suggests an unmodeled feature in front of the support.
        diff = abs(observed - pred)
        risk = (
            ramp((diff - 6) / 10)
            * ramp((n[:, 2] - 0.18) / 0.35)
            * (abs(local - p[:, 2]) < 10)
        )
        protect = np.maximum(protect, risk)
    i, j = mesh.faces.ravel(), np.roll(mesh.faces, 1, axis=1).ravel()
    A = coo_matrix((np.ones(len(i)), (i, j)), shape=(len(points),) * 2).tocsr()
    count = np.maximum(1, A.sum(1).A1)
    for _ in range(4):
        protect = np.maximum(protect, A @ protect / count)
    w = ramp((0.65 - protect) / 0.6)
    for _ in range(3):
        w = 0.5 * w + 0.5 * (A @ w / count)
    w *= ramp((5 - delta) / 2)
    return fix(Mesh((points + w[:, None] * (target - points)) / 96, mesh.faces))[0]


if __name__ == "__main__":
    import json
    import sys

    from body_build import verify
    from edge_select import loss
    from lamp_data import truth
    from relief_build import diagnose
    from relief_probe import dest, inputs

    from audit import plot

    for spec in sys.argv[1:]:
        mode, tag = spec.split("/")
        folder = dest / "combined" / spec
        m, v, lighting = inputs(tag, mode, "candidate")
        p = np.array(
            json.loads((folder / "decision.json").read_text())["attempts"][0]["shell"]
        )
        out = blend(m, v, lighting, p)
        out.save(folder / "blend.glb")
        obj = Mesh.load(folder / "blend.glb")
        verify(obj, None)
        gain = loss(m, v, lighting) - loss(obj, v, lighting)
        print(
            spec,
            gain.round(2),
            round(gain.sum(), 1),
            diagnose(m, v, lighting, p),
            diagnose(obj, v, lighting, p),
            flush=True,
        )
        gt = Mesh.load(dest / spec / "truth.glb") if mode == "fresh" else truth(tag)
        plot(
            "relief/blend-" + mode + "-" + tag + ".png",
            {"target": gt, "prior": m, "blend": obj},
            ["front", "left", "right", -45, 130],
        )
