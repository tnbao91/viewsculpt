"""Score identical cameras. Check caps and floor separately inside accepted recesses."""

import json
import sys

import edge49_review as review
import numpy as np
import rim50_relight
import rim50_review
from caps52_panel import meshes
from caps52_run import dst, images, truth

tags = "pad keys mixed switches thin surface radio arc bank flush low wide raised near stack dual knob loft short tall deck".split()


def run(t):
    info = json.loads((dst / f"{t}.json").read_text()).get("caps", {"selected": False})
    print(t, flush=True)
    gt, a, b = meshes(t)
    np.testing.assert_array_equal(a.faces, b.faces)
    rim50_review.evaluate(t, dst, truth, images(t), info, 0 if t == "radio" else 2)
    rim50_relight.evaluate(t, meshes, dst)
    info = json.loads((dst / f"{t}-before.json").read_text()).get(
        "keybed", dict(selected=False)
    )
    if info["selected"]:
        y, x = np.indices((192, 192))
        left, right, top, bot = info["box"]
        region = (x > left + 5) & (x < right - 5) & (y > top + 5) & (y < bot - 5)
        z, za, zb = [m.render("front", 192)[0] for m in [gt, a, b]]
        floor = np.percentile(z[region], 5)
        plane = region & (abs(z - floor) < 0.3)
        rows = []
        for i, (lo, hi, k, h) in enumerate(info["parts"]):
            area = (x >= lo) & (x < hi) & (y >= k) & (y < h)
            cap = area & (z >= np.percentile(z[area], 90) - 0.25)
            for stage, q in [("before", za), ("after", zb)]:
                rows.append(
                    dict(
                        tag=t,
                        button=i,
                        stage=stage,
                        cap_z_error=float(abs(q[cap] - z[cap]).mean()),
                        floor_z_error=float(abs(q[plane] - z[plane]).mean()),
                        height_error=float(
                            abs(
                                np.median(q[cap])
                                - np.median(q[plane])
                                - np.median(z[cap])
                                + floor
                            )
                        ),
                    )
                )
        review.save(dst / f"{t}-parts.csv", rows)


if __name__ == "__main__":
    if sys.argv[1] == "summary":
        review.dst = dst
        review.tags = tags
        review.summary()
    else:
        for t in sys.argv[1:]:
            run(t)
