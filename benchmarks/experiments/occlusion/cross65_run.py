"""Rebuild via the installed package, then assess exported geometry."""

import sys
import time

import general57_score as score
from cross65_cases import cases, root
from cross65_cases import images as source
from evidence61_cases import size
from general57 import edge49_batch

import viewsculpt

if __name__ == "__main__":
    score.root = root
    mode = sys.argv[1]
    print(viewsculpt.__file__, flush=True)
    edge49_batch.install()
    for t in sys.argv[2:] or cases:
        n = size(t)
        p = root / t
        for v in viewsculpt.prepare(source(t), n, aligned=True):
            rgb = v.rgb.copy()
            rgb[~v.mask] = 230
            deadline = time.monotonic() + 600
            while not edge49_batch.key(rgb).exists():
                if time.monotonic() > deadline:
                    raise TimeoutError(t)
                time.sleep(2)
        r = viewsculpt.reconstruct(source(t), size=n, aligned=True)
        print(t, r.report["multiview"].get("crossfit"), flush=True)
        r.save(p / (mode + ".glb"))
        score.audit(t, mode)
