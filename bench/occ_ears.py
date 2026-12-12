"""Count all silhouette errors in the upper 30 percent of each held view."""

import csv

import numpy as np
from model_audit import names
from topo_probe import Mesh, dest, root
from transfer_review import samples

out = dest.parent / "occlusion" / "release"
with (out / "ears.csv").open("w") as f:
    writer = csv.writer(f)
    writer.writerow(["tag", "version", "angle", "missing", "excess"])
    for tag in ["bunny", "closed"]:
        gt = dict(samples(Mesh.load(root / tag / "reference.glb")))
        for ver, path in [
            ("audit.3", dest / "release" / (tag + ".glb")),
            ("audit.4", out / (tag + ".glb")),
        ]:
            rows = []
            for angle, (z, _) in samples(Mesh.load(path)):
                if angle in names:
                    continue
                a = np.isfinite(gt[angle][0][:58])
                b = np.isfinite(z[:58])
                row = [(a & ~b).sum(), (b & ~a).sum()]
                writer.writerow([tag, ver, angle, *row])
                rows.append(row)
            print(tag, ver, np.sum(rows, 0))
