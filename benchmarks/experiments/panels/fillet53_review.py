"""Score identical cameras. Check caps and floor separately inside accepted recesses."""

import json
import sys

import edge49_review as review
import numpy as np
import rim50_relight
import rim50_review
from fillet53_panel import meshes
from fillet53_run import dst, extra, images, truth

tags = (
    "pad keys mixed switches thin surface radio arc bank flush low wide raised near stack dual knob loft short tall deck".split()
    + extra
)


def run(t):
    info = json.loads((dst / f"{t}.json").read_text()).get(
        "fillet", {"selected": False}
    )
    print(t, flush=True)
    gt, a, b = meshes(t)
    np.testing.assert_array_equal(a.faces, b.faces)
    rim50_review.evaluate(
        t, dst, truth, images(t), info, 0 if t in ["radio", "frame"] else 2
    )
    rim50_relight.evaluate(t, meshes, dst)


if __name__ == "__main__":
    if sys.argv[1] == "summary":
        review.dst = dst
        review.tags = tags
        review.summary()
    else:
        for t in sys.argv[1:]:
            run(t)
