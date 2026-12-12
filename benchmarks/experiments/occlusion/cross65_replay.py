"""Re-evaluate the new decision step using immutable prior exports."""

import json
import sys

from axis62_run import edge49_batch, score, size
from cross65_cases import images as source
from cross65_cases import known, root
from research_maps import predict

import viewsculpt
from viewsculpt import Mesh, prepare
from viewsculpt.multiview import consider_profile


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
        prev = root.parent / "light64/cases" / t
        link(d / "truth.glb", prev / "truth.glb")
        for suf in (".glb", "-score.csv", "-views.csv", ".json"):
            link(d / ("standard" + suf), prev / ("final" + suf))
        # Both revisions start the profile comparison with the exact .63 export.
        initial = root.parent / "cues63/cases" / t
        prefix = "final" if initial.exists() else "standard"
        if not initial.exists():
            initial = prev
        m = Mesh.load(initial / (prefix + ".glb"))
        n = size(t)
        vs = prepare(source(t), n, aligned=True)
        for v in vs:
            predict(v, None)
        report = json.loads((initial / (prefix + ".json")).read_text())
        original = (m.vertices * (n / 2), m.faces, [], report)
        result = consider_profile(vs, n, original)
        print(t, result[3]["multiview"].get("crossfit"), flush=True)
        (d / "final.json").write_text(json.dumps(result[3], indent=2))
        if result is original:
            for suf in (".glb", "-score.csv", "-views.csv"):
                link(d / ("final" + suf), initial / (prefix + suf))
        else:
            assert not (d / "final.glb").is_symlink()
            Mesh(result[0] * 2 / n, result[1]).save(d / "final.glb")
            score.audit(t, "final")
