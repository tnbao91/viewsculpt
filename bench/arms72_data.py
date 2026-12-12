import sys
from pathlib import Path

import material71_cases as c
import numpy as np
import trimesh as tm
from PIL import Image
from scipy.spatial.transform import Rotation

from viewsculpt.mesh import Mesh

root = Path("audit/arms72")
c.root = root
targets = ["Side", "Invert", "Tilt", "Clock", "Stand", "Pin", "Twin", "Rail"]
group = [k + "-base" for k in targets]


def box(ext, p):
    m = tm.creation.box(extents=ext)
    m.apply_translation(p)
    return m


def bar(a, b, r):
    return tm.creation.cylinder(segment=[a, b], radius=r, sections=40)


def render():
    for k, angle in zip(targets[:3], [(0, 0, 90), (0, 0, 180), (0, 25, 0)]):
        old = c.rotation
        c.rotation = lambda v: (
            old(v)
            if isinstance(v, str)
            else Rotation.from_euler("xyz", angle, degrees=True).as_matrix()
        )
        c.render("BoomBox", folder=root, label=k, light=(0.5, 0.64, 0.58))
        c.rotation = old
    examples = [
        [bar((0, -20, -18), (0, -20, 18), 50), bar((0, 24, 0), (0, 86, 0), 2)],
        [box((108, 18, 84), (0, -62, 0)), bar((-30, -57, 0), (-22, 74, 14), 2.3)],
        [box((68, 86, 70), (-40, 0, 0)), bar((-15, 5, 2), (79, 7, 11), 1.6)],
        [
            box((105, 58, 58), (0, -36, 0)),
            bar((-32, -18, 0), (-52, 75, -14), 2.3),
            bar((32, -18, 0), (52, 75, 14), 2.3),
        ],
        [
            box((140, 30, 40), (0, -48, 0)),
            bar((-55, -42, 0), (-55, 48, 0), 2),
            bar((55, -42, 0), (55, 48, 0), 2),
            bar((-56, 48, 0), (56, 48, 0), 2),
        ],
    ]
    for k, pieces in zip(group[3:], examples):
        p = root / k
        p.mkdir(exist_ok=True)
        m = tm.boolean.union(pieces, engine="manifold")
        obj = Mesh(m.vertices / 96, m.faces)
        obj.save(p / "truth.glb")
        for name in c.names:
            z, n = obj.render(name, 192)
            intensity = 0.44 + 0.53 * np.clip(n @ [-0.46, 0.6, 0.65], 0, 1)
            rgb = intensity[:, :, None] * [220, 180, 110]
            Image.fromarray(
                np.dstack([rgb, np.isfinite(z) * 255]).astype("uint8")
            ).save(p / (name + ".png"))
    print("ready", flush=True)
    c.cache(group)


if __name__ == "__main__":
    if sys.argv[1] == "build":
        render()
    else:
        c.run(sys.argv[1], sys.argv[2:] or group)
