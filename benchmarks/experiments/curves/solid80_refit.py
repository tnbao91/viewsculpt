from solid80 import Mesh, old, root, views

from viewsculpt.round_profile import refine

for t in ["Stone", "Banner", "Blue", "Plaque", "Aster", "Dune", "Mist", "Cedar"]:
    p = root / t if (root / t / "base.glb").exists() else old / t
    m = Mesh.load(p / ("base.glb" if p.parent == root else "ship.glb"))
    q, r = refine(m, views(p))
    print(t, r, flush=True)
