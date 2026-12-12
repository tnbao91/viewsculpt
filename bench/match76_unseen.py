import sys

from match76 import base, make, palette, run

strip = [(-33, 18, 20, 14, 57), (-13, -16, 20, 12, 35), (24, 4, 18, 10, 82)]
bridge = [
    (-32, -12, 18, 16, 56),
    (-32, 14, 18, 14, 76),
    (3, -12, 20, 16, 84),
    (40, 14, 16, 14, 44),
]
unseen = {
    "Border": (strip, palette[:3]),
    "Ivory": (strip, [base] * 3),
    "Bridge": (bridge, palette),
    "Mono": (bridge, [base] * 4),
}
if __name__ == "__main__":
    if sys.argv[1] == "build":
        for t, args in unseen.items():
            make(t, *args)
    else:
        run(sys.argv[1], unseen)
