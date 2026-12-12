import json

import rim82_cases as c
from rim82 import measure, release, run

sealed = {
    "Tilt82": ((125, 69, 23, 5, -7, 20, 1), (0.63, 0.55), (-3, 1), 7, 0.93),
    "Vale82": ((121, 71, 28, 6, 8, 26, 1), (0.55, 0.54), (0, 2), 9, 0.71),
    "Fall82": ((127, 72, 21, 5, -5, -24, 1), (0.66, 0.47), (4, -1), 5, 0.82),
    "Plain82": ((109, 68, 23, 5, 6, -20, 1), (0.57, 0.52), (1, 0), 0, 0.74),
}
if __name__ == "__main__":
    import sys

    c.variants.update(sealed)
    if sys.argv[1] == "score":
        (release / "sealed.json").write_text(
            json.dumps(
                {t: measure(t, v[0][5], v[0][4]) for t, v in sealed.items()}, indent=2
            )
        )
    else:
        for t in sealed:
            if sys.argv[1] == "old":
                c.build(t)
            run(t, sys.argv[1])
