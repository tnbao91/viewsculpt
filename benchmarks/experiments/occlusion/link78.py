from pathlib import Path

import numpy as np
import trimesh as tm
from PIL import Image
from scipy import ndimage as nd

from viewsculpt import Mesh, prepare

root = Path("audit/link78")
old = root.parent / "albedo77"
source = root.parent / "material71"


def views(t):
    return prepare(
        {
            k: source / t / (k + ".png")
            for k in ["front", "left", "back", "right", "top"]
        },
        192,
        aligned=True,
    )


def inspect(t):
    m = Mesh.load(old / t / "revised.glb")
    obj = tm.Trimesh(m.vertices * 96, m.faces, process=False)
    print(
        t,
        [
            (len(q.faces), q.bounds.round(2).tolist())
            for q in obj.split(only_watertight=False)
        ][:6],
    )
    stack = []
    for v in views(t):
        if v.name in ["right", "back"]:
            continue
        a = np.isfinite(m.render(v.name, 192)[0])
        b = v.mask
        ref = Mesh.load(source / t / "truth.glb").render(v.name, 192)[0]
        z = m.render(v.name, 192)[0]
        err = np.where(a & b, abs(np.where(a, z, 0) - np.where(b, ref, 0)), 0)
        print(
            v.name,
            [
                (x.start, x.stop, y.start, y.stop)
                for y, x in nd.find_objects(nd.label(b & ~a, np.ones((3, 3)))[0])
                if (x.stop - x.start) * (y.stop - y.start) > 6
            ][:14],
        )
        stack.append(
            np.vstack(
                [
                    np.where(
                        (a & b)[..., None],
                        [115, 130, 142],
                        np.where(
                            a[..., None],
                            [0, 221, 187],
                            np.where(b[..., None], [247, 62, 55], [9, 21, 29]),
                        ),
                    ),
                    np.where(
                        (a & b)[..., None],
                        np.minimum(255, err[..., None] * [8, 3, 1] + [17, 24, 32]),
                        [9, 21, 29],
                    ),
                ]
            )
        )
        if t.startswith("Lantern") and v.name == "front":
            for j in range(39, 59):
                print(
                    j,
                    np.where(b[j, 120:145])[0] + 120,
                    np.where(a[j, 120:145])[0] + 120,
                )
    Image.fromarray(np.hstack(stack).astype("uint8")).resize(
        (1152, 768), Image.Resampling.NEAREST
    ).save(root / (t + ".png"))


if __name__ == "__main__":
    for t in ["Lantern-base", "SheenChair-base", "FlightHelmet-base"]:
        inspect(t)
