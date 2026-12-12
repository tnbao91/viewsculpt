import json

import rim82_cases as c
from rim82 import measure, release, run

extra = {
    "Basin82": ((118, 69, 27, 6, 0, 24, 1), (0.51, 0.52), (4, 2), 8, 0.4),
    "Lake82": ((131, 65, 23, 4, 0, -30, 1), (0.67, 0.5), (0, -1), 7, 0.86),
    "Shelf82": ((121, 75, 29, 6, 0, 16, 2), (0.62, 0.49), (-3, 1), 11, 1),
    "Ramp82": ((117, 74, 21, 5, 6, -21, 1), (0.64, 0.59), (3, 0), 6, 0.72),
}
if __name__ == "__main__":
    import sys

    c.variants.update(extra)
    if sys.argv[1] == "score":
        (release / "hold.json").write_text(
            json.dumps(
                {t: measure(t, v[0][5], v[0][4]) for t, v in extra.items()}, indent=2
            )
        )
    else:
        for t in extra:
            if sys.argv[1] == "old":
                c.build(t)
            run(t, sys.argv[1])
