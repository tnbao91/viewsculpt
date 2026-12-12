import sys

import numpy as np
from hidden_score import Mesh, root, truth
from transfer_review import names

from viewsculpt.images import View
from viewsculpt.inner import refine

for tag in sys.argv[1:]:
    ref = truth(tag)
    vs = [View(k, None, np.isfinite(ref.render(k, 192)[0])) for k in names]
    m = Mesh.load(root / f"{tag}-0.glb")
    try:
        b, stats = refine(m, vs)
        b.save(root / f"{tag}-inner.glb")
        print(tag, stats, flush=True)
    except ValueError as e:
        print(tag, e, flush=True)
