"""Check the central disc in the top view. Use target coordinates only for scoring."""

import numpy as np
from patch46_case import Mesh, dst, model, setup

for tag in ["mug", "cup", "back", "turn", "jug"]:
    x, z, a, r, *_ = setup(tag)
    i, j = np.indices((192, 192))
    disc = np.hypot((j - 95.5) / 96 - x, (i - 95.5) / 96 - z) < r - 0.12
    gt, before, after = [
        obj.render("top", 192)[0][disc]
        for obj in (
            model(tag),
            Mesh.load(dst / f"{tag}-before.glb"),
            Mesh.load(dst / f"{tag}.glb"),
        )
    ]
    print(
        tag,
        disc.sum(),
        "median y",
        np.median([gt, before, after], axis=1),
        "MAE",
        abs(gt - before).mean(),
        abs(gt - after).mean(),
        "changed",
        np.sum(before != after),
        flush=True,
    )
    np.testing.assert_array_equal(before, after)
