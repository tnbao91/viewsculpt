import json

import filter_build
from filter_probe import root
from filter_review import evaluate, truth
from lamp import policy
from relief_probe import inputs

from viewsculpt import Mesh

if __name__ == "__main__":
    d = json.loads((root / "otter/decision.json").read_text())
    m, v, light = inputs("otter", "drift", "candidate")
    folder = root.parent / "lamp/drift/otter/auto"
    filter_build.connector = lambda obj, *_: (obj, {})
    filter_build.collect = lambda *_: {
        k: d[k] for k in ["parts", "accepted", "initial", "proposed"]
    }
    with policy(True):
        path = filter_build.process(
            folder / "candidate.glb", v, folder, root / "lock", 2
        )
    obj = Mesh.load(path)
    models = {"Target": truth("otter"), "Lock": obj}
    evaluate(models)
