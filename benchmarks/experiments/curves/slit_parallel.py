import sys

import numpy as np
from slit_cases import root, scene
from slit_width import make, pics
from tube_cases import review, samples

import viewsculpt
import viewsculpt.sweep as s
from viewsculpt.open_arc import _regions, attempt, validate


def run(tag):
    key, num = tag.split("-")
    if key.isdigit():
        obj = make(int(key), int(num))
        data = pics(obj)
    else:
        obj, data = scene(key, int(num))
    vs = viewsculpt.prepare(data, 192, aligned=True)
    path = root / "probe" / f"retry-{tag}.glb"
    if not path.exists():
        fn = s.residuals
        s.residuals = lambda *a: []
        try:
            s.fit(vs)[0].save(path)
        except ValueError as e:
            print(tag, e, flush=True)
            return
        finally:
            s.residuals = fn
    m = viewsculpt.Mesh.load(path)
    for aa in [1, 2]:
        try:
            trial, info = attempt(m, vs, aa, parallel=True)
        except ValueError as exc:
            print(tag, aa, exc, flush=True)
            continue
        print(
            tag,
            aa,
            validate(info, vs),
            np.round(
                [
                    info["center"],
                    info["width"],
                    info["fraction"],
                    info["after"] / info["before"],
                ],
                3,
            ),
            np.round(info["signed"]),
            np.round(info["gain"]),
            _regions(trial, vs, aa),
            review(trial, dict(samples(obj)))[:3].round(4),
            flush=True,
        )


if __name__ == "__main__":
    for t in sys.argv[1:]:
        run(t)
