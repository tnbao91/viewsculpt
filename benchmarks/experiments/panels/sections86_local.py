import json

import numpy as np
from link78_score import reference
from sections86 import release

from viewsculpt import Mesh

out = {}
for label in ("SheenChair", "SheenChairYaw"):
    gt = Mesh.load(reference(label + "-base"))
    for k in ("reference", "before", "final"):
        m = gt if k == "reference" else Mesh.load(release / (label + "-" + k + ".glb"))
        legs = m.render(45, 192)[0][130:157]
        ref = gt.render(45, 192)[0][130:157]
        a, b = np.isfinite(legs), np.isfinite(ref)
        row = dict(
            extra=int((a & ~b).sum()),
            missing=int((b & ~a).sum()),
            reference_pixels=int(b.sum()),
        )
        if label == "SheenChair":
            z = 95.5 - m.render("back", 192)[0][:, ::-1][94:108, 65:128]
            row.update(
                median=float(np.median(z)),
                wall=float((z < 56).mean()),
                visible=int(np.isfinite(z).sum()),
            )
        out.setdefault(label, {})[k] = row
print(out)
(release / "local.json").write_text(json.dumps(out, indent=2))
