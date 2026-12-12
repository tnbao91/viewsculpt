"""Measure depth of the synthetic slot relative to the two neighboring lands."""

import csv

import numpy as np
from crease_review import Mesh, folder, load, root


def check():
    ref, _, old = load("steps")
    new = Mesh.load(root / "crease-steps.glb")
    # Use the middle of the recess away from its bevels. Both strips used as
    # the front plane are within the base and outside the slot.
    x = np.arange(72, 140)
    with (folder / "steps-slot.csv").open("w") as h:
        w = csv.writer(h)
        w.writerow(["version", "column", "depth_px"])
        for name, m in [("reference", ref), ("audit.17", old), ("audit.18", new)]:
            z = m.render("front", 192)[0]
            base = np.median(z[np.r_[136:138, 151:153]][:, x], 0)
            d = base - np.median(z[143:146, x], 0)
            assert np.isfinite(d).all()
            w.writerows((name, i, v) for i, v in zip(x, d, strict=True))
            print(name, np.percentile(d, [10, 50, 90]), np.mean(d), flush=True)


if __name__ == "__main__":
    check()
