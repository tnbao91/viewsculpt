import sys

import solid80_cases as c
from detail81_run import dst

hold = {
    "Port": ((130, 69, 23, 5, 0, 22, 1), "Loop", (0.54, 0.49), (7, 3), 4),
    "Slot": ((128, 60, 19, 4, 0, -28, 1), "Loop", (0.67, 0.39), (-4, -2), 4),
    "Pocket": ((124, 69, 26, 6, 0, 19, 1), "Inset", (0.61, 0.5), (-4, 2), 7),
    "Tray": ((130, 61, 21, 5, 0, -21, 1), "Inset", (0.67, 0.54), (3, -2), 6),
    "Stamp": ((132, 62, 21, 5, -5, 21, 1), "Ink", None, None, None),
}
blind = {
    "Window": ((111, 78, 22, 6, 0, 26, 1), "Loop", (0.51, 0.63), (-8, 1), 4),
    "Slant": ((121, 66, 17, 4, 7, -25, 1), "Loop", (0.65, 0.45), (6, -3), 4),
    "Well": ((135, 75, 28, 7, 0, 27, 1), "Inset", (0.48, 0.64), (4, 2), 9),
    "Print": ((120, 72, 25, 7, 4, -16, 1), "Ink", None, None, None),
}
fresh = {
    "Lean": ((122, 72, 21, 5, -8, 19, 1), "Loop", (0.60, 0.51), (3, 2), 4),
    "Arch": ((134, 63, 24, 6, 5, -30, 1), "Loop", (0.58, 0.61), (-3, 1), 4),
    "Deep": ((128, 68, 31, 6, 0, -26, 1), "Inset", (0.59, 0.52), (-5, 1), 11),
}
sealed = {
    "Peak": ((116, 74, 18, 5, 9, 24, 1), "Loop", (0.62, 0.48), (-6, -1), 4),
    "Dune": ((132, 66, 24, 5, 0, -23, 1), "Inset", (0.58, 0.58), (2, 1), 8),
    "Delta": ((117, 68, 26, 7, 0, 18, 1), "Inset", (0.65, 0.47), (1, -2), 5),
}
if __name__ == "__main__":
    if "sealed" in sys.argv:
        hold = sealed
    if "fresh" in sys.argv:
        hold = fresh
    if "blind" in sys.argv:
        hold = blind
    c.root = dst
    for t, (params, kind, f, o, d) in hold.items():
        c.cases[t] = params
        if sys.argv[1] == "old":
            c.build(t, kind=kind, fractions=f, offset=o, depth=d)
            if kind == "Ink":
                p = c.inputs(t)["front"]
                a = c.np.array(c.Image.open(p))
                a[44:67, 90:96, :3] = [25, 37, 151]
                a[44:50, 79:107, :3] = [25, 37, 151]
                c.Image.fromarray(a).save(p)
        r = c.reconstruct(
            c.inputs(t),
            size=192,
            aligned=True,
            model=None,
            check_surface=True,
            color=True,
        )
        r.save(dst / (t + sys.argv[1] + ".glb"))
        print(t, r.report.get("links", {}).get("profile"), flush=True)
