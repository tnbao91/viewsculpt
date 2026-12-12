import json
import sys

import light83_run as runner
import solid80_cases as c
from light83_run import Image, Mesh, np, run, views
from stereo84 import release

runner.release = release
objects = {
    "Seal": (
        (126, 68, 22, 5, 0, 25, 1),
        (0.56, 0.48),
        (2, 2),
        7,
        2,
        [-0.55, 0.66, 0.50],
    ),
    "Badge": (
        (133, 74, 24, 6, -5, -23, 2),
        (0.49, 0.58),
        (-3, 0),
        8,
        2,
        [0.52, 0.64, 0.54],
    ),
    "Cap": (
        (123, 70, 20, 6, 6, 30, 1),
        (0.60, 0.43),
        (0, -1),
        5,
        2,
        [0.30, -0.15, 0.94],
    ),
    "Pad": (
        (136, 64, 22, 5, 0, -17, 1),
        (0.52, 0.54),
        (-2, 1),
        6,
        2,
        [-0.3, 0.9, 0.28],
    ),
    "Dock": (
        (125, 72, 23, 5, 5, 21, 1),
        (0.55, 0.55),
        (4, -3),
        7,
        1,
        [0.22, 0.83, 0.51],
    ),
    "Pit": (
        (136, 77, 25, 7, -7, -29, 2),
        (0.56, 0.48),
        (0, 1),
        11,
        3.5,
        [-0.67, 0.42, 0.61],
    ),
    "Slot": (
        (128, 65, 18, 4, 0, 16, 1),
        (0.64, 0.51),
        (-2, 0),
        4,
        0,
        [0.58, 0.57, 0.58],
    ),
    "Label": (
        (130, 72, 21, 5, 0, 26, 1),
        (0.54, 0.51),
        (0, 0),
        0,
        0,
        [-0.61, 0.52, 0.59],
    ),
}


unseen = {
    "Tile": (
        (124, 73, 22, 7, -3, 28, 2),
        (0.51, 0.54),
        (-1, 3),
        9,
        2,
        [-0.45, 0.73, 0.51],
    ),
    "Tab": (
        (139, 60, 23, 4, 7, -21, 1),
        (0.62, 0.50),
        (1, -2),
        6,
        2,
        [0.53, 0.36, 0.76],
    ),
    "Pin": ((120, 69, 21, 6, 1, 18, 1), (0.53, 0.61), (3, 0), 5, 2, [0.1, -0.51, 0.85]),
    "WellB": (
        (137, 71, 24, 6, 0, -26, 2),
        (0.56, 0.52),
        (1, 0),
        8,
        2.5,
        [0.63, 0.54, 0.55],
    ),
    "Arch": (
        (127, 68, 20, 4, -6, 19, 1),
        (0.62, 0.46),
        (2, 2),
        6,
        1.5,
        [-0.37, 0.8, 0.45],
    ),
    "Decal": (
        (134, 76, 23, 6, 0, -24, 1),
        (0.51, 0.51),
        (0, 0),
        0,
        0,
        [0.5, 0.58, 0.64],
    ),
}


independent = {
    "Stone": (
        (129, 68, 22, 6, 4, 24, 1),
        (0.59, 0.54),
        (-3, 2),
        8,
        2,
        [-0.5, 0.48, 0.72],
    ),
    "Island": (
        (136, 72, 24, 4, -6, -27, 2),
        (0.52, 0.5),
        (0, -1),
        7,
        2,
        [0.32, 0.73, 0.60],
    ),
    "Stamp": (
        (123, 71, 22, 5, 0, 22, 1),
        (0.59, 0.44),
        (4, 1),
        6,
        2,
        [0.48, -0.48, 0.72],
    ),
    "Step": (
        (131, 64, 21, 5, 5, -18, 1),
        (0.56, 0.55),
        (-2, -1),
        5,
        2,
        [-0.5, 0.52, 0.69],
    ),
    "Plate": (
        (128, 75, 22, 6, -3, 32, 2),
        (0.48, 0.53),
        (0, 2),
        10,
        2,
        [0.71, 0.37, 0.59],
    ),
    "Pool": (
        (132, 70, 24, 6, -4, 23, 1),
        (0.59, 0.48),
        (-2, -1),
        8,
        2,
        [-0.2, 0.95, 0.23],
    ),
    "BoxB": (
        (134, 73, 23, 6, 0, -28, 2),
        (0.57, 0.51),
        (0, 1),
        9,
        3,
        [0.59, 0.55, 0.59],
    ),
    "InkB": ((120, 66, 21, 5, 0, 21, 1), (0.56, 0.50), (0, 0), 0, 0, [0.21, 0.6, 0.77]),
}


validation = {
    "Knob": (
        (127, 73, 24, 5, 5, -29, 2),
        (0.52, 0.45),
        (2, 1),
        8,
        2,
        [0.47, 0.59, 0.65],
    ),
    "Block": (
        (140, 68, 21, 6, 0, 24, 1),
        (0.54, 0.51),
        (-1, 3),
        6,
        2,
        [-0.45, 0.68, 0.57],
    ),
    "Bump": (
        (132, 76, 24, 6, -4, 20, 2),
        (0.61, 0.56),
        (-3, 0),
        7,
        2,
        [0.58, -0.4, 0.71],
    ),
    "Hollow": (
        (130, 71, 22, 6, 0, -30, 2),
        (0.58, 0.48),
        (-1, 2),
        9,
        3,
        [0.65, 0.39, 0.65],
    ),
    "Sink": (
        (125, 66, 20, 5, 6, 18, 1),
        (0.53, 0.54),
        (0, -2),
        7,
        1.5,
        [-0.38, 0.69, 0.61],
    ),
    "Mark": (
        (133, 69, 22, 6, 0, 25, 2),
        (0.51, 0.52),
        (0, 0),
        0,
        0,
        [-0.42, 0.61, 0.66],
    ),
}


def prepare():
    c.root = release.parent
    for t, (p, frac, offset, d, r, light) in objects.items():
        c.cases[t] = p
        c.build(
            t,
            kind=(
                "Raised"
                if t
                in (
                    "Seal",
                    "Badge",
                    "Cap",
                    "Pad",
                    "Tile",
                    "Tab",
                    "Pin",
                    "Stone",
                    "Island",
                    "Stamp",
                    "Step",
                    "Plate",
                    "Knob",
                    "Block",
                    "Bump",
                )
                else "plain"
                if t in ("Label", "Decal", "InkB", "Mark")
                else "Inset"
            ),
            fractions=frac,
            offset=offset,
            depth=d,
            bevel=r,
        )
        path = c.root / t
        m = Mesh.load(path / "truth.glb")
        for v in views(path):
            z, n = m.render(v.name, 192)
            rgb = (0.35 + 0.65 * np.clip(n @ (v.R @ light), 0, 1))[..., None] * [
                96,
                146,
                187,
            ]
            if t in ("Label", "Decal", "InkB", "Mark"):
                y, x = np.indices(z.shape)
                world = (
                    np.stack(
                        ((x - 95.5) / 96, (95.5 - y) / 96, np.where(v.mask, z / 96, 0)),
                        axis=-1,
                    )
                    @ v.R
                )
                local = world @ c.rotation(p[5])
                mask = (
                    (abs(local[..., 0]) < 0.48)
                    & (abs(local[..., 1] - 0.49) < 0.23)
                    & (local[..., 2] > 0.09)
                )
                rgb[mask] *= 0.6
                rgb[mask & (local[..., 0] < -0.42)] *= 1.55
            Image.fromarray(np.dstack((rgb, 255 * v.mask)).astype("uint8")).save(
                path / (v.name + ".png")
            )


if __name__ == "__main__":
    suffix = "_blind"
    if len(sys.argv) > 2:
        objects = unseen
        suffix = "_unseen"
    if sys.argv[-1] == "independent":
        objects = independent
        suffix = "_independent"
    if sys.argv[-1] == "validation":
        objects = validation
        suffix = "_validation"
    if sys.argv[1] == "prepare":
        prepare()
    else:
        tag = sys.argv[1]
        rows = {}
        for t, (p, *_) in objects.items():
            rows[t] = run(
                t,
                "control",
                tag,
                path=release.parent / t,
                pose=(p[5], p[4]),
                save=tag == "top" and suffix in ("_independent", "_validation"),
            )
            rows[t]["light"] = "world"
            (release / (tag + suffix + ".json")).write_text(json.dumps(rows, indent=2))
