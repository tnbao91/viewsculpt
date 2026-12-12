"""Paired wheels on new variations, retaining two observed failures as controls."""

import sys
from pathlib import Path

import edge49_batch
import general57_score as score
import rings68_cases as base

import viewsculpt

root = Path("audit/inner69")
old = ["unequal", "rim-only"]
fresh = {
    "inside-high": (134, 22, 39, 4, 102, 84, (0.44, 0.56, 0.65), [[0.14], []]),
    "inside-low": (134, 22, 39, 4, 102, 84, (0.44, 0.56, 0.65), [[0.74], []]),
    "skew": (
        148,
        24,
        37,
        6,
        115,
        108,
        (-0.44, 0.56, 0.65),
        [[0.31, 0.74], [0.18, 0.67]],
    ),
    "reverse": (
        148,
        24,
        37,
        6,
        115,
        108,
        (-0.44, 0.56, 0.65),
        [[0.18, 0.67], [0.31, 0.74]],
    ),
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
                    (p / filename).symlink_to(
                        "../../rings68/"
                        + t
                        + "/"
                        + filename.replace("standard", "final")
                    )
            r = viewsculpt.reconstruct(source(t), aligned=True, size=192)
            print(t, r.report["multiview"].get("radial"), flush=True)
            r.save(p / (mode + ".glb"))
            score.audit(t, mode)
