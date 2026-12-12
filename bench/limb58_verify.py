import sys
import time

from limb58_holdout import images as new_images
from limb58_holdout import tests
from limb58_run import alltags, edge49_batch, images, out, reconstruct, score

import viewsculpt

print(viewsculpt.__file__, flush=True)
score.root = out
edge49_batch.install()
tags = [
    "chair-256",
    "new-table",
    "new-stool",
    "horse-up-256",
    "new-bench",
    "new-horse-up",
]
tags += [t for t in alltags + ["new-" + t for t in tests] if t not in tags]
for t in tags[int(sys.argv[1]) :: 3]:
    fresh = t.startswith("new-")
    start = time.monotonic()
    r = reconstruct(
        (new_images if fresh else images)(t),
        size=256 if fresh or t.endswith("256") else 192,
        aligned=True,
    )
    r.save(out / t / "final.glb")
    print(t, time.monotonic() - start, flush=True)
    score.audit(t, "final")
