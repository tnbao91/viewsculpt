"""Additional openings evaluated with new light directions after wheel freeze."""

import sys

from arms72_data import bar
from light74_cases import Mesh, box, c, np, root, tm, write

from viewsculpt.images import ROT

holdout = {
    "Disk": ("right", (-0.27, 0.39), False, 31),
    "Oval": ("top", (0.32, 0.44), True, 47),
    "Corner": ("back", (-0.46, -0.33), True, 23),
    "Sleeve": ("front", (-0.5, 0.36), False, 34),
    "Pit": ("top", (0.56, 0.28), False, 82),
    "Oblique": ("left", (-0.31, 0.61), True, 19),
}


def build():
    for t, (v, s, encoded, h) in holdout.items():
        obj = box([122, 118, 108], [0, 0, 0])
        if t == "Sleeve":
            obj = bar((0, 0, -54), (0, 0, 54), 65)
        if t in ["Disk", "Oval", "Sleeve"]:
            cut = bar((3, -4, 54 - h), (3, -4, 58), 39)
            if t == "Oval":
                cut.apply_scale([1.18, 0.77, 1])
        else:
            cut = box([78, 72, h + 4], [0, 0, 56 - h / 2])
            if t == "Corner":
                cut = tm.boolean.difference(
                    [cut, box([60, 54, h + 12], [32, 28, 56 - h / 2])],
                    engine="manifold",
                )
            if t == "Pit":
                cut = box([38, 38, h + 4], [0, 0, 56 - h / 2])
            if t == "Oblique":
                cut.apply_transform(tm.transformations.rotation_matrix(0.36, [0, 0, 1]))
        truth = tm.boolean.difference([obj, cut], engine="manifold")
        write(
            t,
            Mesh(truth.vertices @ ROT[v] / 96, truth.faces),
            v,
            np.array(s),
            encoded=encoded,
        )
    print("ready", flush=True)
    c.cache(list(holdout))


def run(mode):
    for t, (v, s, encoded, h) in holdout.items():
        opts = (
            {}
            if mode == "standard"
            else dict(
                shadow_lights=(v, *s),
                shadow_opposite=None if encoded else root / t / "second.png",
            )
        )
        c.run(mode, [t], **opts)


if __name__ == "__main__":
    if sys.argv[1] == "build":
        build()
    else:
        run(sys.argv[1])
