import json

import numpy as np
from detail81_hold import blind, dst, fresh, hold, sealed
from solid80_cases import cases, root

from viewsculpt import Mesh
from viewsculpt.mesh import rotation

data = {}
for t, (params, kind, *_) in {
    **hold,
    **blind,
    **fresh,
    **sealed,
    "Inset": (cases["Inset"], "Inset"),
}.items():
    if kind != "Inset":
        continue
    folder = root / t if t == "Inset" else dst / t
    data[t] = []
    for path in [folder / "truth.glb", dst / (t + "old.glb"), dst / (t + "new.glb")]:
        obj = Mesh.load(path)
        m = Mesh(obj.vertices @ rotation(-params[5]).T, obj.faces)
        z = m.render("front", 192)[0]
        mask = np.isfinite(z)
        top = np.flatnonzero(mask.any(1))[0]
        end = (
            top
            + 10
            + np.flatnonzero(mask[top + 10 :].sum(1) < mask.sum(1).max() * 0.4)[0]
        )
        y = (top + end) // 2
        wall = np.median(
            z[
                top + round(0.105 * (end - top)) : top + round(0.135 * (end - top)),
                85:107,
            ]
        )
        floor = np.median(z[y - 5 : y + 5, 85:107])
        data[t].append(round(float(wall - floor), 2))
print(data)
(dst / "release/depth.json").write_text(json.dumps(data, indent=2))
