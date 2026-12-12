"""Evaluate displacement on the waist after GLB export."""

import numpy as np
from radial66_trial import mat, root

from viewsculpt import Mesh

for t in mat.tags[2:]:
    for k in ["truth", "standard", "final"]:
        m = Mesh.load(root / t / (k + ".glb"))
        z = np.array(
            [np.median(m.render(a, 192)[0][135:156, 95:97]) for a in range(0, 360, 45)]
        )
        print(t, k, "depth", np.round(z[1::2] - z[::2], 4))
