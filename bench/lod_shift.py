"""Score local alignment only. Never feed these shifts to reconstruction."""

import csv

import numpy as np
import trimesh
from relight import relight
from scipy import ndimage as nd
from signal_audit import dest, luminance, region, target

from viewsculpt import Mesh

folder = dest.parent / "lod/verified"


def components():
    obj, _ = target()
    tm = trimesh.Trimesh(obj.vertices, obj.faces, process=False)
    groups = {"left": [], "mouth": [], "right": []}
    for c in trimesh.graph.connected_components(
        tm.face_adjacency, nodes=np.arange(len(tm.faces))
    ):
        if len(c) == 640:
            x = tm.triangles_center[c, 0].mean()
            groups["left" if x < -0.25 else "right" if x > 0.15 else "mouth"].extend(c)
    return {k: Mesh(obj.vertices, obj.faces[g]) for k, g in groups.items()}


def features(obs):
    v = np.stack(
        [
            luminance(obs),
            relight(obs, np.array([0.8, 0.2, 0.55])),
            relight(obs, np.array([-0.45, -0.75, 0.48])),
        ]
    )
    v = np.nan_to_num(v)
    return v - nd.gaussian_filter(v, (0, 1.6, 1.6))


def corr(x, y):
    a = x - x.mean(-1, keepdims=True)
    b = y - y.mean(-1, keepdims=True)
    return (a * b).sum(-1) / np.maximum(
        1e-9, np.sqrt((a * a).sum(-1) * (b * b).sum(-1))
    )


def evaluate(ref, obs, mask):
    y, x = np.where(mask)
    shifts = np.indices((17, 17)).reshape(2, -1).T - 8
    score = np.array([corr(ref[0, y, x], obs[0, y + dy, x + dx]) for dy, dx in shifts])
    dy, dx = shifts[score.argmax()]

    def test(dy, dx):
        return corr(ref[1:, y, x], obs[1:, y + dy, x + dx]).mean()

    return dict(
        dx=dx,
        dy=dy,
        base=score[144],
        peak=score.max(),
        other=test(0, 0),
        shifted=test(dy, dx),
    )


def run():
    groups = components()
    with (folder / "shift.csv").open("w") as f:
        writer = None
        for angle in ["front", 10, -10, 25, -25, 37, -40]:
            mask, full, _ = region(384, angle)
            ref = features(full)
            for name in ["repaired", "80000", "20000"]:
                obj = Mesh.load(folder / f"otter-{name}.glb").render(angle, 384)
                obs = features(obj)
                good = nd.binary_erosion(
                    np.isfinite(obj[0]), iterations=10
                ) & nd.binary_erosion(np.isfinite(full[0]), iterations=2)
                for k, g in groups.items():
                    z = g.render(angle, 384)[0]
                    visible = mask & np.isclose(z, full[0], rtol=0, atol=1e-4)
                    m = nd.binary_dilation(visible, iterations=2) & good
                    if (good & visible).sum() < 30:
                        continue
                    row = dict(
                        angle=angle,
                        name=name,
                        part=k,
                        visible=visible.sum(),
                        used=(visible & good).sum(),
                        depth_gap=np.median(
                            obj[0][visible & good] - full[0][visible & good]
                        ),
                        **evaluate(ref, obs, m),
                    )
                    if writer is None:
                        writer = csv.DictWriter(f, fieldnames=row)
                        writer.writeheader()
                    writer.writerow(row)
                    if name == "80000":
                        print(
                            angle,
                            k,
                            *[round(float(v), 2) for v in list(row.values())[3:]],
                        )


if __name__ == "__main__":
    run()
