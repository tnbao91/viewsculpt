from time import sleep

import numpy as np
from arms72_data import c, group, root

from viewsculpt.extremity import frames, proposals, repair

c.score.root = root
for t in group:
    d = root / t
    for _ in range(150):
        if (d / "standard-score.csv").exists():
            break
        sleep(1)
    if not (d / "standard.glb").exists():
        continue
    m = c.Mesh.load(d / "standard.glb")
    vs = c.viewsculpt.prepare(c.images(t), 192, aligned=True)
    planes = frames(m, vs)
    print(
        t,
        np.round([planes[k][1].max() for k in [(0, 2), (0, 1), (1, 2)]], 1),
        [(axes, len(p)) for axes, p, w in proposals(planes)],
        flush=True,
    )
    b, changes = repair(m, vs)
    if changes:
        print(changes, flush=True)
        b.save(d / "pilot.glb")
        c.score.audit(t, "pilot")
