"""New geometry and world-space lights after packing audit 85."""

import json
import sys

import solid80_cases as c
from parallax85 import r, release
from stereo84_blind import Image, Mesh, np, views

items = {
    "Rise": (
        (131, 72, 22, 6, -6, 22, 2),
        (0.55, 0.47),
        (3, 1),
        7,
        2,
        [0.56, -0.48, 0.67],
    ),
    "Lift": (
        (127, 68, 24, 5, 4, -26, 1),
        (0.52, 0.56),
        (-2, 0),
        6,
        1,
        [-0.51, 0.41, 0.75],
    ),
    "Pebble": (
        (137, 73, 21, 6, 0, 28, 2),
        (0.47, 0.54),
        (1, -2),
        9,
        3,
        [0.68, 0.4, 0.61],
    ),
    "Pinch": (
        (122, 71, 19, 5, 6, 17, 1),
        (0.54, 0.48),
        (-1, 1),
        5,
        1.5,
        [0.31, -0.37, 0.87],
    ),
    "Bar": (
        (133, 68, 22, 6, -4, -20, 1),
        (0.60, 0.53),
        (2, 2),
        7,
        2.5,
        [0.4, 0.81, 0.42],
    ),
    "Bank": (
        (129, 70, 23, 5, 0, -31, 2),
        (0.59, 0.52),
        (0, -1),
        -9,
        2.5,
        [0.51, 0.6, 0.6],
    ),
    "Tunnel": (
        (132, 76, 24, 5, 3, 27, 2),
        (0.56, 0.49),
        (2, 1),
        -8,
        3,
        [-0.4, 0.74, 0.54],
    ),
    "Sheet": (
        (126, 70, 21, 6, 0, 21, 1),
        (0.55, 0.54),
        (0, 0),
        0,
        0,
        [0.29, 0.61, 0.72],
    ),
}


def prepare():
    c.root = release.parent
    for t, (p, frac, off, h, b, light) in items.items():
        c.cases[t] = p
        c.build(
            t,
            kind="Raised" if h > 0 else "Inset" if h < 0 else "plain",
            fractions=frac,
            offset=off,
            depth=abs(h),
            bevel=b,
            raised_bevel=b,
        )
        path = c.root / t
        m = Mesh.load(path / "truth.glb")
        for v in views(path):
            z, n = m.render(v.name, 192)
            rgb = (0.29 + 0.71 * np.clip(n @ (v.R @ light), 0, 1))[..., None] * [
                202,
                126,
                84,
            ]
            if h == 0:
                y, x = np.indices(z.shape)
                local = (
                    np.stack([x - 95.5, 95.5 - y, np.where(v.mask, z, 0)], -1)
                    @ v.R
                    @ c.rotation(p[5])
                )
                a, d, f = local.transpose(2, 0, 1)
                u = np.minimum(44 - abs(a), 22 - abs(d - 46))
                rgb[(u > 0) & (f > 9)] *= np.clip(
                    1.25 - u[(u > 0) & (f > 9)] * 0.16, 0.52, 1.24
                )[:, None]
            Image.fromarray(np.dstack((rgb, v.mask * 255)).astype("uint8")).save(
                path / (v.name + ".png")
            )


if __name__ == "__main__":
    tag = sys.argv[1]
    if tag == "prepare":
        prepare()
    else:
        r.release = release
        rows = {}
        for t, (p, *_) in items.items():
            rows[t] = r.run(
                t,
                "control",
                tag,
                path=release.parent / t,
                pose=(p[5], p[4]),
                save=tag == "final",
            )
            (release / (tag + "_blind.json")).write_text(json.dumps(rows, indent=2))
