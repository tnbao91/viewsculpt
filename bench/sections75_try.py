from pathlib import Path

import numpy as np
import planes73_metrics as scoring
from planes73_metrics import metrics

from viewsculpt import prepare
from viewsculpt.sections import proposal

root = Path("audit/sections75")
scoring.root = root
for p in sorted(Path("audit/planes73").glob("*/revised.glb")):
    t = p.parent.name
    vs = prepare(
        {k: p.parent / (k + ".png") for k in ("front", "left", "back", "right", "top")},
        192,
        aligned=True,
    )
    try:
        m, info = proposal(vs)
    except ValueError as e:
        print(t, e)
        continue
    q = root / t
    q.mkdir(exist_ok=True)
    for name, src in [("truth", "truth"), ("standard", "revised")]:
        (q / (name + ".glb")).write_bytes((p.parent / (src + ".glb")).read_bytes())
    m.save(q / "trial.glb")
    rows = metrics(t, "trial")
    print(
        t,
        info,
        len(m.faces),
        np.mean([[r["depth_mae"], r["normal_deg"], r["iou"]] for r in rows[5:]], 0),
    )
