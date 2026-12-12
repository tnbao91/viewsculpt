import json

import numpy as np
from body_build import verify
from edge_select import loss
from part_build import blank, join
from relief_probe import dest, inputs

from viewsculpt import Mesh

if __name__ == "__main__":
    m, v, lighting = inputs(step="candidate")
    d = dest / "side/cub"
    ps = np.array(json.loads((d / "peaks.json").read_text())[:3])
    for count in [2, 3]:
        for name, r, h in [
            ("union", 0, 0),
            ("tight", 1, 0.6),
            ("medium", 1.2, 0.3),
            ("wide", 1.36, 0.08),
            ("flat", 1.55, -0.06),
        ]:
            try:
                q = ps[:count]
                b = blank(m, q, 192, r, h) if r else m
                out = join(b, q, 192)
                path = d / (name + str(count) + ".glb")
                out.save(path)
                obj = Mesh.load(path)
                verify(obj, 2)
                gain = loss(m, v, lighting) - loss(obj, v, lighting)
                print(name, count, gain.round(1), gain.sum().round(1), flush=True)
            except ValueError as err:
                print(name, count, str(err)[:50])
