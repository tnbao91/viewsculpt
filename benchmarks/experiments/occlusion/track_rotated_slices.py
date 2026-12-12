"""Verify spatial overlap and component transitions after rotating before imaging."""

import numpy as np
from scipy.spatial.transform import Rotation
from track_slices import Mesh, count, dest, grid, shape

for tag, sample, angles in [
    ("reverse", "trio", [-12, -21]),
    ("tilt", "trio", [15, 17]),
    ("unseen", "sprout", [-10, -24]),
]:
    ref = shape(sample)
    rot = Rotation.from_euler("xy", angles, degrees=True).as_matrix()
    gt = grid(Mesh(ref.vertices @ rot.T, ref.faces), 192, 0, 192)
    for ver in ["tracks", "rescue"]:
        p = dest / f"{ver}-{tag}.glb"
        if not p.exists():
            continue
        v = grid(Mesh.load(p), 192, 0, 192)
        mismatch = [j for j in range(192) if count(gt[j]) != count(v[j])]
        print(
            tag,
            ver,
            "miss",
            np.sum(gt & ~v),
            "extra",
            np.sum(v & ~gt),
            "volume IoU",
            round(np.sum(gt & v) / np.sum(gt | v), 5),
            "wrong counts",
            len(mismatch),
            mismatch,
        )
