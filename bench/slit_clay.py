"""Run installed versions with identical raw images, reload and measure the output."""

import sys

from slit_cases import Mesh, dest, scene
from tube_cases import review, samples, verify

import viewsculpt

if __name__ == "__main__":
    method = sys.argv[1]
    print(viewsculpt.__file__, flush=True)
    assert ("/tubes/final25/" if method == "old" else "/slit/") in viewsculpt.__file__
    for key in sys.argv[2:]:
        name, angle = key.split("-")
        obj, data = scene(name, int(angle))
        try:
            r = viewsculpt.reconstruct(data, size=192, fusion="clay", aligned=True)
            m = Mesh.load(r.save(dest / f"{method}-{key}.glb"))
            print(
                key,
                r.report["initialization"],
                verify(m, None),
                review(m, dict(samples(obj))),
                flush=True,
            )
        except ValueError as e:
            print(key, e, flush=True)
