import sys
from pathlib import Path

import numpy as np
import trimesh as tm
from PIL import Image
from research_geometry import reconstruct

from viewsculpt import Mesh
from viewsculpt.mesh import rotation

root = Path("audit/solid80")
names = ("front", "left", "back", "right", "top")
cases = {
    "Marquee": (132, 54, 16, 4, 0, 22, 1),
    "Kiosk": (98, 76, 19, 5, -7, -19, 1),
    "Plaque": (142, 43, 11, 3, 4, -16, 1),
    "Board": (152, 67, 20, 7, 9, 28, 2),
    "Lightbox": (130, 45, 24, 6, -5, -31, 2),
    "Case": (124, 78, 42, 12, 0, 33, 0),
    "Brick": (140, 68, 34, 6, 0, -18, 0),
    "Inset": (122, 62, 24, 6, 0, 23, 1),
    "Loop": (126, 65, 20, 4, 0, -17, 1),
}


def inputs(t):
    return {k: root / t / (k + ".png") for k in names}


def build(
    t,
    *,
    kind=None,
    fractions=(0.72, 0.56),
    offset=(0, 0),
    depth=4,
    bevel=2,
    raised_bevel=2,
):
    kind = kind or t
    width, h, d, r, pitch, yaw, posts = cases[t]

    def box(size, rad=0):
        b = tm.creation.box(np.asarray(size) - 2 * rad)
        if not rad:
            return b
        sphere = tm.creation.icosphere(3, rad)
        return tm.convex.convex_hull(
            (b.vertices[:, None, :] + sphere.vertices).reshape(-1, 3)
        )

    panel = box([width, h, d], r)
    if kind in ["Inset", "Loop", "Raised"]:
        tool = box([width * fractions[0], h * fractions[1], d + 2 * depth], bevel)
        tool.apply_translation([*offset, 0])
        if kind == "Inset":
            tool.apply_translation([0, 0, d])
        if kind == "Raised":
            tool = box(
                [width * fractions[0], h * fractions[1], depth + 3], raised_bevel
            ).apply_translation([*offset, d / 2 + (depth - 3) / 2])
            panel = tm.boolean.union([panel, tool], engine="manifold")
        else:
            panel = tm.boolean.difference([panel, tool], engine="manifold")
    panel.apply_transform(
        tm.transformations.rotation_matrix(np.deg2rad(pitch), [1, 0, 0])
    )
    if posts:
        panel.apply_translation([0, h / 2 + 7, 0])
        items = [panel, box([width * 0.68, 10, 48], 3).apply_translation([0, -47, 0])]
        for x in [0] if posts == 1 else [-width * 0.24, width * 0.24]:
            items.append(
                tm.creation.cylinder(
                    radius=4, height=64, sections=32, segment=[[x, -48, 0], [x, 16, 0]]
                )
            )
        panel = tm.boolean.union(items, engine="manifold")
    v = panel.vertices @ rotation(yaw).T
    v = (v - (v.max(0) + v.min(0)) / 2) * 1.68 / np.ptp(v, axis=0).max()
    m = Mesh(v, panel.faces)
    (root / t).mkdir(exist_ok=True)
    m.save(root / t / "truth.glb")
    for k, path in inputs(t).items():
        z, n = m.render(k, 192)
        rgb = (0.26 + 0.74 * np.clip(n @ [-0.62, 0.62, 0.48], 0, 1))[..., None] * [
            233,
            174,
            77,
        ]
        Image.fromarray(
            np.dstack([rgb, 255 * np.isfinite(z)]).clip(0, 255).astype("uint8")
        ).save(path)


if __name__ == "__main__":
    for t in cases:
        print(t, flush=True)
        if sys.argv[1] == "base":
            build(t)
        res = reconstruct(
            inputs(t), size=192, aligned=True, model=None, check_surface=True
        )
        res.save(root / t / (sys.argv[1] + ".glb"))
        print(res.report.get("links"), flush=True)
