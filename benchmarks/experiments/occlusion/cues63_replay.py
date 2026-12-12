"""Re-evaluate the new decision step using immutable prior exports."""

import json
import sys

from axis62_run import edge49_batch, score, size
from cues63_cases import images as source
from cues63_cases import known, root
from research_maps import predict

import viewsculpt
from viewsculpt import Mesh, prepare
from viewsculpt.multiview import consider_occlusion


def link(dest, src):
    if not dest.exists():
        dest.symlink_to(src.resolve())


if __name__ == "__main__":
    edge49_batch.install()
    print(viewsculpt.__file__, flush=True)
    score.root = root / "replay"
    for t in sys.argv[1:] or list(reversed(known)):
        d = score.root / t
        d.mkdir(parents=True, exist_ok=True)
        prev = root.parent / "axis62/cases" / t
        link(d / "truth.glb", prev / "truth.glb")
        for suf in (".glb", "-score.csv", "-views.csv", ".json"):
            link(d / ("standard" + suf), prev / ("final" + suf))
        m = Mesh.load(d / "standard.glb")
        n = size(t)
        vs = prepare(source(t), n, aligned=True)
        for v in vs:
            predict(v, None)
        report = json.loads((d / "standard.json").read_text())
        original = (m.vertices * (n / 2), m.faces, [], report)
        result = consider_occlusion(vs, n, original)
        print(t, result[3]["multiview"].get("occluded"), flush=True)
        (d / "final.json").write_text(json.dumps(result[3], indent=2))
        if result is original:
            for suf in (".glb", "-score.csv", "-views.csv"):
                link(d / ("final" + suf), prev / ("final" + suf))
        else:
            assert not (d / "final.glb").is_symlink()
            Mesh(result[0] * 2 / n, result[1]).save(d / "final.glb")
            score.audit(t, "final")
