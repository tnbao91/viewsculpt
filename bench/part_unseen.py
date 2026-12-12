"""Fixed random layout and false-front stress tests without re-tuning."""

import json

import numpy as np
import trimesh
from model_audit import ROOT, names, photo
from part_build import infer
from part_fit import shape
from part_holdout import blob
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

from viewsculpt import Mesh, prepare


def run():
    rng = np.random.default_rng(6417)
    out = []
    for k in range(5):
        rad = rng.uniform([54, 54, 38], [74, 76, 60])
        body = blob([0, 0, 0], rad, 5)
        src = Mesh(body.vertices.copy(), body.faces.copy())
        angle = np.arange(4) * np.pi / 2 + rng.uniform(0, 1.5)
        r = rng.uniform(0.33, 0.74, 4)
        centers = (
            np.stack([r * np.cos(angle), r * np.sin(angle), np.sqrt(1 - r * r)], axis=1)
            * rad
        )
        dims = rng.uniform([5, 4, 3.5], [11, 10, 8], (4, 3))
        extras = [blob(c, s, 4) for c, s in zip(centers, dims)]
        full = trimesh.util.concatenate([body, *extras])
        gt = Mesh(full.vertices.copy(), full.faces.copy())
        for label in ["raised", "front-only"]:
            views = prepare(
                {
                    a: photo(
                        *(gt if label == "raised" or a == "front" else src).render(
                            a, 192
                        )
                    )
                    for a in names
                },
                192,
                aligned=True,
            )
            ps = infer(src, views)
            xyz = np.array([shape(p[:7], p[7], 192)[0] for p in ps]).reshape(-1, 3)
            distance = cdist(centers, xyz)
            i, j = linear_sum_assignment(distance)
            delta = distance[i, j]
            matched = int((delta < 2).sum()) if label == "raised" else 0
            row = dict(
                case=k,
                label=label,
                matched=matched,
                extra=len(ps) - matched,
                delta=delta.tolist(),
                params=np.array(ps).tolist(),
                centers=centers.tolist(),
                radii=dims.tolist(),
            )
            print(k, label, matched, len(ps) - matched, delta.round(3), flush=True)
            out.append(row)
    (ROOT / "audit/parts/unseen.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    run()
