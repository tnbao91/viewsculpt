import sys

import numpy as np
from body_probe import grid
from freeform import Mesh, reference, root
from scipy import ndimage as nd

for key in sys.argv[1:]:
    m = (
        reference("horse-up")
        if key == "ref"
        else Mesh.load(root / f"{key}-horse-up.glb")
    )
    a = grid(m, 192, 0, 192)
    for j in range(100, 165, 5):
        v = a[j]
        ids, n = nd.label(v)
        print(
            key,
            j,
            " ".join(
                str(
                    tuple(
                        np.argwhere(ids == k).mean(0).round().astype(int).tolist()
                        + [int((ids == k).sum())]
                    )
                )
                for k in range(1, n + 1)
            ),
        )
