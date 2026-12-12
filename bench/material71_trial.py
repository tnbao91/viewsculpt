import sys
import time

from material71_cases import Mesh, images, root, score, tags, viewsculpt

from viewsculpt.polish import filtered

score.root = root
for t in sys.argv[1:] or tags:
    p = root / t
    end = time.time() + 450
    while not (p / "standard.glb").exists():
        if time.time() > end:
            raise TimeoutError(t)
        time.sleep(1)
    vs = viewsculpt.prepare(images(t), 192, aligned=True)
    m = Mesh.load(p / "standard.glb")
    for mode, s, k in [("gentle", 0.17, 10), ("wide", 0.36, 28)]:
        b = filtered(m, vs, s, k)
        b.save(p / (mode + ".glb"))
        score.audit(t, mode)
