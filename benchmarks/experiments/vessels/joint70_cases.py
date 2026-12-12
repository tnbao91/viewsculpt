"""Paired wheels on new variations, retaining two observed failures as controls."""

import sys
from pathlib import Path

import edge49_batch
import general57_score as score
import rings68_cases as base

import viewsculpt

root = Path("audit/joint70")
old = ["unequal", "rim-only", "inside-high", "inside-low", "skew", "reverse"]
fresh = {
    "tilt": (
        146,
        26,
        43,
        5,
        130,
        116,
        (0.58, -0.32, 0.59),
        [[0.28, 0.83], [0.41, 0.77]],
    ),
    "everted": (
        146,
        26,
        43,
        5,
        130,
        116,
        (0.58, -0.32, 0.59),
        [[0.41, 0.77], [0.28, 0.83]],
    ),
    "one-cut": (128, 22, 34, 3, 59, 84, (-0.55, -0.36, 0.72), [[0.38], [0.25]]),
    "rim-split": (154, 24, 41, 7, 92, 112, (-0.45, 0.36, 0.77), [[0.21, 0.9], []]),
}
source = base.images
if __name__ == "__main__":
    base.root = root
    if sys.argv[1] == "build":
        base.generate(fresh)
    else:
        score.root = root
        edge49_batch.install()
        print(viewsculpt.__file__, flush=True)
        mode = sys.argv[1]
        for t in sys.argv[2:] or fresh:
            p = root / t
            if t in old and not p.exists():
                p.mkdir()
                for filename in [
                    "truth.glb",
                    "front.png",
                    "left.png",
                    "back.png",
                    "right.png",
                    "top.png",
                    "standard.glb",
                    "standard-score.csv",
                ]:
                    (p / filename).symlink_to("../../inner69/" + t + "/" + filename)
            r = viewsculpt.reconstruct(source(t), aligned=True, size=192)
            print(t, r.report["multiview"].get("radial"), flush=True)
            r.save(p / (mode + ".glb"))
            score.audit(t, mode)
