"""Ablate rods in known meshes, measure actual geometric restoration."""

from itertools import permutations

import numpy as np
import trimesh

from viewsculpt.extremity import repair
from viewsculpt.images import View
from viewsculpt.mesh import Mesh
from viewsculpt.metrics import score
from viewsculpt.surface import conflicts


def fixture(axes, sign, lean, width=2.3, n=128, offset=0):
    block = trimesh.creation.box(extents=[48, 56, 44])
    block.apply_translation([0, 0, -12])
    a = np.array([offset, 0, 8.0])
    b = np.array([offset + lean, 7, 53.0])
    arm = trimesh.creation.cylinder(radius=width, segment=[a, b], sections=32)
    full = trimesh.boolean.union([block, arm], engine="manifold")

    def orient(m):
        v = m.vertices[:, axes] / (n / 2)
        v[:, axes.index(2)] *= sign
        f = (
            m.faces
            if np.linalg.det(
                np.eye(3)[:, axes] * np.where(np.array(axes) == 2, sign, 1)
            )
            > 0
            else m.faces[:, ::-1]
        )
        return Mesh(np.array(v), np.ascontiguousarray(f))

    m = orient(block)
    ref = orient(full)
    vs = [
        View(k, None, np.isfinite(ref.render(k, n)[0]))
        for k in ("front", "left", "back", "right", "top")
    ]
    return m, ref, vs


if __name__ == "__main__":
    for axes in permutations(range(3)):
        for sign in [1, -1]:
            m, ref, vs = fixture(axes, sign, 16)
            b, info = repair(m, vs)

            def stats(obj):
                return np.round(
                    np.mean(
                        [
                            [s["iou"], s["depth_mae"], s["normal_deg"]]
                            for a in (27, 71, 138, -37, -105, -169)
                            for s in [score(ref.render(a, 128), obj.render(a, 128))]
                        ],
                        0,
                    ),
                    4,
                )

            assert not len(conflicts(b.vertices, b.faces)[0])
            print(axes, sign, len(info), stats(m), stats(b), flush=True)
