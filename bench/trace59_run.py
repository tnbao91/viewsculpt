import sys
import time
from pathlib import Path

from general57 import images
from limb58_holdout import images as new_images
from limb58_holdout import tests
from limb58_run import alltags, edge49_batch, reconstruct, score

import viewsculpt

target = Path("audit/trace59")
tags = ["new-horse-up", "new-stool", "new-chair"]
tags += [t for t in alltags + ["new-" + t for t in tests] if t not in tags]


def paths(t):
    return (new_images if t.startswith("new-") else images)(t)


def run(t, mode="final"):
    p = target / t
    p.mkdir(exist_ok=True)
    for name in [
        "truth.glb",
        "final.glb",
        "final-score.csv",
        "final-views.csv",
        "final.json",
    ]:
        dest = p / name.replace("final", "standard")
        if not dest.exists():
            dest.symlink_to(Path("../../limb58") / t / name)
    start = time.monotonic()
    r = reconstruct(
        paths(t),
        size=256 if t.endswith("256") or t.startswith("new-") else 192,
        aligned=True,
    )
    print(t, time.monotonic() - start, r.report["multiview"].get("trace"), flush=True)
    r.save(p / f"{mode}.glb")
    score.root = target
    score.audit(t, mode)


if __name__ == "__main__":
    print(viewsculpt.__file__, flush=True)
    edge49_batch.install()
    for t in tags[int(sys.argv[1]) :: 3] if sys.argv[1].isdigit() else sys.argv[1:]:
        run(t)
