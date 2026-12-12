import numpy as np
from lamp import lights, policy
from model_audit import names
from plane_fit import groups
from warp_batch import out, source
from warp_build import read

from viewsculpt import Mesh, prepare

dest = out.parent.parent / "plane"


def inputs(case="drift/robot"):
    base, src, _, _ = source(case)
    folder = out.parent / "regular" / case
    m = Mesh.load(folder / read(folder / "decision.json")["selected"])
    v = prepare({k: base / (k + ".png") for k in names}, 192, aligned=True)
    info = read(src / "run.json")["lighting"]
    with policy(info["separate"], info.get("world_axis")):
        light = lights(m, v)
    return m, v, light


if __name__ == "__main__":
    m, v, light = inputs()
    for a in v:
        for mask, z, n, p, t, box in list(groups(m, a, light))[:7]:
            print(
                a.name,
                p,
                round(t, 2),
                len(z),
                np.array(box),
                np.percentile(z, [5, 50, 95]).round(2),
                np.percentile(n, [5, 50]).round(3),
            )
