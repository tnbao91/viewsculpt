"""Replay the final stage and verify which complete builds can be reused bit-for-bit."""

import json
import shutil
import sys

import numpy as np
from hidden_review import Mesh, names, root, target

from viewsculpt import inner
from viewsculpt.images import View

assert "/local/final/isolate/" in inner.__file__
dst = root.parent / "local/release"
prev = root.parent / "inner/release"
for tag in sys.argv[1:]:
    a = Mesh.load(root / f"{tag}-0.glb")
    b = Mesh.load(prev / f"{tag}.glb")
    ref = target(tag)
    views = [View(k, None, np.isfinite(ref.render(k, 192)[0])) for k in names]
    m, report = inner.refine(a, views)
    assert np.array_equal(b.vertices, m.vertices) and np.array_equal(
        b.faces, m.faces
    ), tag
    print(tag, "identical", report["depth_max"], flush=True)
    shutil.copy2(prev / f"{tag}.glb", dst / f"{tag}.glb")
    info = json.loads((prev / f"{tag}.json").read_text())
    info["audit_replay"] = dict(
        full_build="audit.29", final_stage="audit.30", geometry_identical=True
    )
    info["inner"] = report
    (dst / f"{tag}.json").write_text(json.dumps(info, indent=2, allow_nan=False))
