import sys

from planes73_cases import box, c, np, render, tm

tags = ["Inset", "Raised", "Solid", "Hollow"]


def slope(sign):
    slab = box([128, 98, 60], [0, 0, 0])
    pts = np.array(
        [
            [i * a, j * b, 30 + sign * d]
            for a, b, d in [(32, 25, -1), (25, 18, 4)]
            for i in [-1, 1]
            for j in [-1, 1]
        ]
    )
    cut = tm.convex.convex_hull(pts)
    op = tm.boolean.difference if sign < 0 else tm.boolean.union
    return op([slab, cut], engine="manifold")


if __name__ == "__main__":
    if sys.argv[1] == "build":
        render("Solid", box([128, 98, 60], [0, 0, 0]))
        render("Inset", slope(-1))
        render("Raised", slope(1))
        render(
            "Hollow",
            tm.boolean.difference(
                [box([128, 98, 60], [0, 0, 0]), box([46, 48, 80], [0, 0, 0])],
                engine="manifold",
            ),
        )
        print("ready", flush=True)
        c.cache(tags)
    else:
        c.run(sys.argv[1], tags)
