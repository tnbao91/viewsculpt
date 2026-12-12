import numpy as np
from sweep79_blind import c, fresh, root
from sweep79_score import order

from viewsculpt import Mesh, prepare
from viewsculpt.footprint_pair import repair

print(c.viewsculpt.__file__)
for t in order + list(fresh):
    p = root / t
    m = Mesh.load(p / "final.glb")
    v = prepare({k: p / (k + ".png") for k in c.names}, 192, aligned=True)
    q, info = repair(m, v)
    ship = Mesh.load(p / "ship.glb")
    assert np.array_equal(q.vertices, ship.vertices) and np.array_equal(
        q.faces, ship.faces
    ), t
    print(t, info["selected"], flush=True)
