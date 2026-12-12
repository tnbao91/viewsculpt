"""Test a short connector between coincident endpoints and a nearby fitted cap."""

import numpy as np
import trimesh
from body_build import verify
from curve_build import paths, tube
from edge_select import loss
from lamp import lights
from lod_repair import decimate, fix

from viewsculpt import Mesh


def links(rows, parts):
    for row in rows:
        (p, r), (q, _) = paths([row], 192)
        for i in (0, -1):
            if np.linalg.norm(p[i] - q[i]) > r:
                continue
            point = (p[i] + q[i]) / 2
            for x, y, rx, ry, *_ in parts:
                shift = x - 95.5 - point[0]
                span = 95.5 - y - ry - point[1]
                if abs(shift) < r and r < span < 7 * r:
                    yield point, shift, span, r


def join(obj, line, r):
    base = trimesh.Trimesh(obj.vertices * 96, obj.faces, process=False)
    out = trimesh.boolean.union([base, tube(line, r)], engine="manifold")
    m = fix(Mesh(np.array(out.vertices) / 96, np.array(out.faces, dtype="i")))[0]
    return fix(decimate(m, 80000))[0] if len(m.faces) > 80000 else m


if __name__ == "__main__":
    import json

    from filter_probe import root
    from lamp import policy
    from relief_probe import inputs

    d = json.loads((root / "otter/decision.json").read_text())
    obj = Mesh.load(root / "otter/ridges.glb")
    _, v, _ = inputs("otter", "drift", "candidate")
    with policy(True):
        light = lights(obj, v)
    base = loss(obj, v, light)
    for point, dx, h, r in links(d["accepted"], d["parts"]):
        print(point, dx, h, r)
        for i, z in enumerate([0, -0.15, -0.3, 0.15]):
            for j, x in enumerate([0, -0.07, 0.07]):
                line = np.linspace(point + [x, 0, z], point + [dx + x, h + 0.65, z], 9)
                try:
                    m = join(obj, line, r)
                    path = root / f"link-{i}-{j}.glb"
                    m.save(path)
                    m = Mesh.load(path)
                    verify(m, 2)
                    print(i, j, (base - loss(m, v, light)).round(2), flush=True)
                except (ValueError, AssertionError) as e:
                    print(i, j, str(e)[:70])
