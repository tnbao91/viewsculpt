"""Post-freeze CPU checks. The input shadow is generated from the reference only."""

import sys

from light74_blind import ROT, Mesh, bar, box, c, np, root, tm, write

fresh = {
    "Slot": ("left", (0.29, -0.48), True, 38),
    "Hex": ("top", (-0.45, -0.23), False, 29),
    "Pair": ("right", (0.24, 0.31), False, 26),
    "Blind": ("front", (-0.35, 0.25), True, 24),
    "Pipe": ("front", (0.22, 0.53), False, 44),
}


def build():
    for t, (k, s, enc, h) in fresh.items():
        base = box([146, 128, 104], [0, 0, 0])
        cut = bar((0, 0, 52 - h), (0, 0, 54), 37)
        if t == "Slot":
            cut = tm.convex.convex_hull(
                np.vstack(
                    [bar((x, -8, 52 - h), (x, -8, 54), 22).vertices for x in [-29, 34]]
                )
            )
        if t == "Hex":
            cut = tm.creation.cylinder(
                segment=[(7, 9, 52 - h), (7, 9, 54)], radius=41, sections=6
            )
        if t == "Pair":
            cut = tm.boolean.union(
                [box([32, 56, h + 2], [x, 0, 53 - h / 2]) for x in [-32, 32]],
                engine="manifold",
            )
        if t == "Pipe":
            base = tm.creation.cylinder(radius=70, height=104, sections=144)
        if t != "Blind":
            base = tm.boolean.difference([base, cut], engine="manifold")
        write(
            t,
            Mesh(base.vertices @ ROT[k] / 96, base.faces),
            k,
            np.array(s),
            noise=t == "Slot",
            encoded=enc,
        )


def run(mode):
    c.score.root = root
    for t, (k, s, enc, h) in fresh.items():
        opts = (
            {}
            if mode == "standard"
            else dict(
                shadow_lights=(k, *s),
                shadow_opposite=None if enc else root / t / "second.png",
            )
        )
        result = c.viewsculpt.reconstruct(
            c.images(t), aligned=True, model=None, size=192, **opts
        )
        result.save(root / t / (mode + ".glb"))
        print(t, result.report.get("shadow"), flush=True)
        c.score.audit(t, mode)


if __name__ == "__main__":
    if sys.argv[1] == "build":
        build()
    else:
        run(sys.argv[1])
