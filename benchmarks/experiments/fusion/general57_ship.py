"""Exercise the installed default API against frozen input images."""

import sys
import time

from general57 import edge49_batch, images, reconstruct, root, tags
from general57_fresh import fresh
from general57_score import audit

import viewsculpt

print(viewsculpt.__file__, flush=True)
edge49_batch.install()
for t in (tags + fresh)[int(sys.argv[1]) :: 4]:
    start = time.monotonic()
    try:
        r = reconstruct(images(t), size=192, aligned=True)
        r.save(root / t / "final.glb")
        print(t, time.monotonic() - start, r.report["multiview"], flush=True)
        audit(t, "final")
    except ValueError as e:
        print(t, e, flush=True)
