import sys

from match76 import base, c, make, palette, root, run

parts = [(-42, 12, 18, 16, 72), (2, -22, 24, 12, 58), (47, -4, 14, 10, 40)]
extra = (-42, -22, 18, 12, 46)
grid = [
    (-40, -16, 24, 16, 58),
    (-40, 16, 24, 20, 76),
    (30, -16, 18, 16, 52),
    (30, 16, 18, 20, 64),
]
fresh = {
    "Triple": (parts, palette[:3]),
    "Uniform": (parts, [base] * 3),
    "Hidden": (parts + [extra], [base] * 4),
    "Stack": (grid, palette),
    "SameDye": (grid, [palette[1]] * 4),
    "Partial": (parts + [extra], palette),
    "SixWays": ([(x, z, w, d, 60) for x, z, w, d, h in parts], [base] * 3),
}
if __name__ == "__main__":
    if sys.argv[1] == "build":
        for t, args in fresh.items():
            make(t, *args)
        assert all(
            (root / "Uniform" / (k + ".png")).read_bytes()
            == (root / "Hidden" / (k + ".png")).read_bytes()
            for k in c.names
        )
    else:
        run(sys.argv[1], fresh)
