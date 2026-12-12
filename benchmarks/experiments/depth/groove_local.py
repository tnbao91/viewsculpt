"""Separate actual slot depth, absolute floor error and adjacent surface error."""

import numpy as np
from groove_cases import fixture, out
from groove_depth import depths
from groove_detect import Mesh

for tag, view, vert, rows, span, versions in [
    ("panel", "back", True, (112, 121, 130), (65, 119), ["Raw", "Preserved"]),
    ("paint", "front", False, (106, 117, 127), (63, 134), ["relief19", "Preserved"]),
]:
    ref = fixture(tag)
    truth = depths(ref, view, vert, rows, span)
    for version in versions:
        obj = Mesh.load(out / f"{version}-{tag}.glb")
        d = depths(obj, view, vert, rows, span)
        print(
            tag,
            version,
            "reference",
            np.median(truth, axis=0),
            "result",
            np.median(d, axis=0),
            "MAE",
            np.abs(d - truth).mean(0),
        )
