"""Test response with mild smoothing, noise and lossy encoding applied to sRGB."""

import csv
import io

import numpy as np
from edge49_review import save
from gamma56_eval import inputs
from gamma56_summary import dst, folder
from PIL import Image
from scipy.ndimage import gaussian_filter

from viewsculpt import prepare
from viewsculpt.shadow_depth import fit, infer, response

rows = []
rng = np.random.default_rng(56105)
for r in csv.DictReader((folder / "truth.csv").open()):
    vs = prepare(inputs(folder / r["id"], "srgb"), 192, aligned=True)
    v = vs[0]
    g = v.rgb.mean(2)
    buf = io.BytesIO()
    Image.fromarray(g.astype("uint8")).save(buf, "JPEG", quality=90)
    jpeg = np.array(Image.open(buf), float)
    for kind, x in [
        ("clean", g),
        ("noise", np.clip(g + rng.normal(0, 2, g.shape), 0, 255)),
        ("blur", gaussian_filter(g, 0.65)),
        ("jpeg", jpeg),
    ]:
        for method in ["auto", "srgb"]:
            row = dict(
                id=r["id"],
                count=r["count"],
                kind=kind,
                method=method,
                chosen="",
                error="",
                detected="",
                status="accepted",
            )
            try:
                y, info = response(x, v.mask, method)
                row["chosen"] = info["transfer"]
                row["error"] = abs(infer(y, v.mask)[0] - float(r["depth"]))
                row["detected"] = len(fit(vs, y)[1])
            except (ValueError, IndexError) as e:
                row["status"] = str(e)
            rows.append(row)
save(dst / "noise.csv", rows)
for kind in ["clean", "noise", "blur", "jpeg"]:
    for method in ["auto", "srgb"]:
        a = [
            r
            for r in rows
            if r["kind"] == kind and r["method"] == method and r["status"] == "accepted"
        ]
        print(
            kind,
            method,
            len(a),
            sum(int(r["count"]) != r["detected"] for r in a),
            sum(r["chosen"] == "linear" for r in a),
            np.mean([r["error"] for r in a]) if a else "",
        )
