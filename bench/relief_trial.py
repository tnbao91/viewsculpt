import json
import sys

import numpy as np
from body_build import verify
from edge_parts import alternatives
from edge_select import loss
from lamp import policy
from lamp_data import root
from relief_detect import propose
from relief_probe import dest, inputs

from viewsculpt import Mesh


def trial(mode, tag):
    mesh, v, lighting = inputs(tag, mode, "candidate")
    folder = dest / mode / tag
    folder.mkdir(exist_ok=True, parents=True)
    ps = []
    for q, stats, rows in propose(mesh, v, lighting):
        print(
            tag,
            q.round(2),
            stats.round(2),
            [(k, np.round(row, 2).tolist()) for k, *row in rows],
            flush=True,
        )
        ps.append(q)
    (folder / "peaks.json").write_text(json.dumps(np.array(ps).tolist()))
    if not ps:
        return
    src = root / mode / tag / ("rotated" if mode == "world" else "auto")
    info = json.loads((src / "run.json").read_text())["lighting"]
    with policy(info["separate"], info.get("world_axis")):
        out, log = alternatives(mesh, v, ps, [])
    print(log, "delta", loss(out, v, lighting) - loss(mesh, v, lighting), flush=True)
    out.save(folder / "trial.glb")
    print(verify(Mesh.load(folder / "trial.glb"), None), flush=True)


if __name__ == "__main__":
    for pair in sys.argv[1:]:
        trial(*pair.split("/"))
