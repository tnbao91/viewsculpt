import json
import sys

import edge49_batch
from radial66_trial import mat, old, root, score, size

import viewsculpt

edge49_batch.install()
score.root = root
print(viewsculpt.__file__, flush=True)
for t in sys.argv[1:] or ["flask", *mat.tags]:
    special = t in mat.tags
    d = root / t
    d.mkdir(exist_ok=True)
    r = viewsculpt.reconstruct(
        mat.images(t) if special else old.images(t),
        size=192 if special else size(t),
        aligned=True,
    )
    r.save(d / "final.glb")
    print(t, r.report["multiview"].get("radial"), flush=True)
    (d / "final.json").write_text(json.dumps(r.report, indent=2, default=str))
    if (d / "truth.glb").exists():
        score.audit(t, "final")
    else:
        assert (d / "final.glb").read_bytes() == (
            mat.dst / t / "final.glb"
        ).read_bytes()
