import sys

from match76 import base, make, palette, run

points = [
    (-43, 9, 14, 12, 64),
    (-18, -19, 20, 14, 46),
    (10, 23, 18, 10, 80),
    (40, -3, 22, 12, 58),
]
steps = [(-43, -18, 14, 16, 44), (-43, 14, 14, 12, 64), (36, -18, 20, 16, 76)]
extra = {
    "Quad": (points, palette),
    "Ranks": (points, [base] * 4),
    "Elbow": (steps, palette[:3]),
    "Gold": (steps, [palette[2]] * 3),
    "Blank": (steps, [base] * 3),
}
if __name__ == "__main__":
    if sys.argv[1] == "build":
        for t, args in extra.items():
            make(t, *args)
    else:
        run(sys.argv[1], extra)
