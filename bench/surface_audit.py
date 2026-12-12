"""Test uniform smoothing and a normal-aware alternative. Record regressions too."""

import csv
import sys

import numpy as np
from model_audit import DIR, OUT, N, tags
from oblique_audit import angles, renders
from scipy.sparse import coo_matrix

from viewsculpt import Mesh
from viewsculpt.mesh import normals
from viewsculpt.metrics import score


def smooth(mesh, edge, steps):
    f = mesh.faces
    v = mesh.vertices.copy()
    a, b = f.ravel(), np.roll(f, 1, axis=1).ravel()
    w = np.ones(len(a))
    if edge:
        n = normals(v, f)
        w = np.exp(-np.sum((n[a] - n[b]) ** 2, axis=1) / 0.09)
    mat = coo_matrix((w, (a, b)), shape=(len(v), len(v))).tocsr()
    mat += mat.T
    degree = np.maximum(1e-10, mat.sum(1).A)
    for _ in range(steps):
        v += 0.48 * (mat @ v / degree - v)
    return Mesh(v, f)


def run(tag):
    with (DIR / f"{tag}-selection.csv").open() as file:
        name = next(csv.DictReader(file))["method"]
    model = Mesh.load(DIR / f"{tag}-{name}.glb")
    truth = Mesh.load(
        DIR / "pot-truth.glb" if tag == "pot" else OUT / tag / "truth.glb"
    )

    def all_views(m):
        yield from renders(m)
        for yaw in [37, 65, 125, 155, -135, -45, "front"]:
            yield m.render(yaw, N)

    refs = list(all_views(truth))
    output = DIR / "surface"
    output.mkdir(exist_ok=True)
    with (output / f"{tag}.csv").open("w") as file:
        writer = None
        for variant, edge, count in [
            ("base", False, 0),
            ("light", False, 5),
            ("heavy", False, 18),
            ("edge", True, 10),
        ]:
            obj = smooth(model, edge, count)
            if variant == "light":
                obj.save(output / f"{tag}.glb")
            values = []
            for view, a, b in zip(
                angles + [37, 65, 125, 155, -135, -45, "front"], refs, all_views(obj)
            ):
                row = dict(
                    asset=tag, method=name, variant=variant, angle=view, **score(a, b)
                )
                if writer is None:
                    writer = csv.DictWriter(file, fieldnames=row)
                    writer.writeheader()
                writer.writerow(row)
                values.append(
                    [row[k] for k in ["iou", "depth_mae", "normal_deg", "detail_corr"]]
                )
            print(
                tag,
                variant,
                np.round(np.mean(values[:-1], 0), 4),
                "front detail",
                round(values[-1][-1], 3),
                flush=True,
            )


if __name__ == "__main__":
    for tag in sys.argv[1:] or tags:
        run(tag)
