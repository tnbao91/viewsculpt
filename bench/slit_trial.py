import json
import sys

import numpy as np
from slit_cases import Mesh, root

from viewsculpt import prepare
from viewsculpt.open_arc import attempt
from viewsculpt.sweep import residuals


def run(f):
    data = dict(np.load(f.with_suffix(".npz")))
    vs = prepare(data, 192, aligned=True)
    obj = Mesh.load(f)
    try:
        residuals(obj, vs)
        print(f.stem, "clean", flush=True)
        return
    except ValueError:
        pass
    try:
        m, r = attempt(obj, vs)
        try:
            r["remaining"] = residuals(m, vs)
        except ValueError:
            r["remaining"] = "bad"
        m.save(f.with_name("fit-" + f.name))
        f.with_suffix(".json").write_text(json.dumps(r))
        print(
            f.stem,
            *np.round([r["fraction"], r["width"], r["after"] / r["before"]], 3),
            np.round(r["signed"]),
            np.round(r["gain"]),
            r["remaining"],
            flush=True,
        )
    except ValueError as e:
        print(f.stem, e, flush=True)


if __name__ == "__main__":
    for f in sorted((root / "probe").glob("*.glb")):
        if f.stem.split("-")[0] in sys.argv[1:]:
            run(f)
