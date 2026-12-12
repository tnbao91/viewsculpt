import json
import sys

import solid80_cases as c
from light83_run import Image, Mesh, np, release, run, views

# World-space illumination, bevel radius, and pose differ from the pilot.
objects = {
    "Cove": (
        (120, 71, 24, 6, -4, 24, 1),
        (0.56, 0.45),
        (5, -1),
        8,
        1.25,
        [-0.22, 0.91, 0.35],
    ),
    "Quartz": (
        (126, 67, 23, 5, 3, -27, 1),
        (0.61, 0.56),
        (-4, 1),
        9,
        3,
        [0.61, 0.52, 0.59],
    ),
    "Loft": (
        (139, 75, 26, 6, 0, -17, 2),
        (0.59, 0.52),
        (3, 3),
        8,
        1.75,
        [0.45, -0.32, 0.82],
    ),
    "Cut": (
        (122, 70, 19, 5, 0, 20, 1),
        (0.63, 0.52),
        (0, 0),
        5,
        0,
        [-0.38, 0.59, 0.71],
    ),
    "Vault": (
        (128, 70, 24, 7, 8, 30, 1),
        (0.48, 0.44),
        (0, 1),
        10,
        4,
        [0.6, 0.7, 0.37],
    ),
    "Lip": (
        (133, 63, 24, 6, -5, -19, 1),
        (0.60, 0.52),
        (1, -2),
        6,
        2.5,
        [0.15, 0.15, 0.97],
    ),
}


def prepare():
    c.root = release.parent
    for t, (p, frac, offset, d, r, light) in objects.items():
        c.cases[t] = p
        c.build(t, kind="Inset", fractions=frac, offset=offset, depth=d, bevel=r)
        path = c.root / t
        m = Mesh.load(path / "truth.glb")
        for v in views(path):
            z, n = m.render(v.name, 192)
            rgb = (0.35 + 0.65 * np.clip(n @ (v.R @ light), 0, 1))[..., None] * [
                96,
                146,
                187,
            ]
            Image.fromarray(np.dstack((rgb, 255 * v.mask)).astype("uint8")).save(
                path / (v.name + ".png")
            )


if __name__ == "__main__":
    if sys.argv[1] == "prepare":
        prepare()
    else:
        tag = sys.argv[1]
        rows = {}
        for t, (p, *_) in objects.items():
            rows[t] = run(t, "control", tag, path=release.parent / t, pose=(p[5], p[4]))
            rows[t]["light"] = "world"
            (release / (tag + "_blind.json")).write_text(json.dumps(rows, indent=2))
