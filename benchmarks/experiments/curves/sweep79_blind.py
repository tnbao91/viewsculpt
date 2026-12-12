"""Paired CPU runs on additional synthetic panels, after freezing both wheels."""

import sys

from sweep79_cases import c, root, shape, shapes

fresh = {
    "Lime": (126, 19, 42, 5, 21),
    "Oak": (116, 21, 48, -6, -24),
    "Red": (136, 24, 39, 0, 11),
    "Gold": (108, 17, 41, -9, -15),
}
shapes.update(fresh)
if __name__ == "__main__":
    mode = sys.argv[1]
    print(c.viewsculpt.__file__, flush=True)
    c.root = root
    for t in fresh:
        if mode == "before":
            shape(t)
        r = c.viewsculpt.reconstruct(
            c.images(t), aligned=True, size=192, model=None, check_surface=True
        )
        r.save(root / t / (mode + ".glb"))
        print(t, r.report.get("links"), flush=True)
