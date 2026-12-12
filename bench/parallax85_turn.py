"""Fresh positive and negative cases for the horizontal section hypothesis."""

import runpy
import sys
from pathlib import Path

import numpy as np
import trimesh as tm
from parallax85 import release
from PIL import Image

from viewsculpt import Mesh

objects = {
    "Spindle": [
        (30, -70),
        (32, -65),
        (18, -55),
        (15, -32),
        (29, -21),
        (22, 6),
        (16, 42),
        (20, 55),
        (9, 69),
    ],
    "Urn": [
        (19, -70),
        (26, -64),
        (44, -41),
        (48, -15),
        (40, 7),
        (20, 35),
        (19, 63),
        (24, 68),
    ],
    "Orb": [
        (27, -67),
        (30, -61),
        (11, -49),
        (8, -22),
        (26, -15),
        (42, 1),
        (45, 24),
        (34, 51),
        (18, 64),
        (9, 68),
    ],
    "Reel": [(44, -60), (44, -53), (28, -48), (28, 48), (44, 53), (44, 60)],
    "Square": None,
    "Stripe": None,
    "Gradient": None,
}
fresh = {
    "Decanter": [
        (29, -66),
        (35, -59),
        (40, -35),
        (41, -14),
        (35, 0),
        (19, 19),
        (13, 23),
        (12, 54),
        (17, 61),
        (17, 66),
    ],
    "Token": [
        (21, -62),
        (34, -59),
        (38, -41),
        (34, -23),
        (12, 0),
        (22, 11),
        (29, 24),
        (32, 39),
        (24, 54),
        (9, 63),
    ],
    "Drum": [
        (50, -47),
        (50, -40),
        (39, -30),
        (36, -23),
        (36, 27),
        (48, 37),
        (50, 43),
        (50, 48),
    ],
    "PlainCone": [(44, -60), (14, 60)],
    "Taper": None,
    "Tower": None,
    "BoxFoot": None,
}


holdout = {
    "BellBase": [
        (47, -65),
        (47, -59),
        (36, -50),
        (21, -34),
        (12, 0),
        (14, 29),
        (24, 46),
        (27, 54),
        (23, 65),
    ],
    "TallFlask": [
        (22, -70),
        (35, -62),
        (32, -10),
        (22, 19),
        (12, 26),
        (10, 67),
        (14, 71),
    ],
    "RoundCap": [
        (36, -62),
        (30, -54),
        (25, -40),
        (27, 32),
        (29, 38),
        (39, 47),
        (25, 60),
        (11, 62),
    ],
    "Facet": [(29, -65), (38, -45), (35, 9), (22, 20), (19, 65)],
    "Obelisk": None,
    "Pillar": None,
}


def prepare():
    for name, profile in objects.items():
        folder = release.parent / name
        folder.mkdir(exist_ok=True)
        if profile:
            shape = tm.creation.revolve(
                [(0, profile[0][1]), *profile, (0, profile[-1][1])],
                sections=8 if name == "Facet" else 88,
            )
            if name in ("Urn", "Orb", "TallFlask"):
                shape.apply_scale([1, 0.88, 1])
        else:
            foot = tm.creation.cylinder(
                radius=48, height=12, sections=80
            ).apply_translation([0, 0, -58])
            body = tm.creation.box([46, 48, 121]).apply_translation([0, 0, 5])
            if name in ("Taper", "Tower", "BoxFoot", "Obelisk", "Pillar"):
                radius = {
                    "Taper": 32,
                    "Tower": 27,
                    "BoxFoot": 30,
                    "Obelisk": 33,
                    "Pillar": 24,
                }[name]
                body = tm.convex.convex_hull(
                    np.array(
                        [
                            [x * r, y * r, z]
                            for r, z in [(radius, -54), (13, 65)]
                            for x in [-1, 1]
                            for y in [-1, 1]
                        ]
                    )
                )
                if name == "BoxFoot":
                    foot = tm.creation.box([86, 86, 12]).apply_translation([0, 0, -58])
            shape = tm.boolean.union([foot, body], engine="manifold")
        xyz = shape.vertices[:, [0, 2, 1]] * [1, 1, -1]
        m = Mesh(
            (xyz - (xyz.min(0) + xyz.max(0)) / 2) * 1.68 / np.ptp(xyz, axis=0).max(),
            shape.faces,
        )
        m.save(folder / "truth.glb")
        for k in ("front", "back", "left", "right", "top"):
            z, n = m.render(k, 192)
            y, x = np.indices(z.shape)
            tone = 0.32 + 0.68 * np.clip(n @ [-0.59, 0.53, 0.59], 0, 1)
            if name == "Stripe":
                tone *= np.where((x // 6) % 2, 0.54, 1)
            if name == "Gradient":
                tone *= np.clip(0.7 + (95 - x) * 0.009, 0.35, 1)
            rgb = tone[:, :, None] * [107, 179, 156]
            Image.fromarray(
                np.dstack([rgb, np.isfinite(z) * 255]).astype("uint8")
            ).save(folder / (k + ".png"))


if __name__ == "__main__":
    if sys.argv[-1] == "fresh":
        objects = fresh
    if sys.argv[-1] == "holdout":
        objects = holdout
    if sys.argv[1] == "prepare":
        prepare()
    else:
        sys.argv[2:] = ["parallax85/" + t for t in objects]
        runpy.run_path(
            str(Path(__file__).with_name("parallax85_external.py")), run_name="__main__"
        )
