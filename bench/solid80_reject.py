from solid80 import Mesh, old, root, views

from viewsculpt.contour import errors, project
from viewsculpt.multiview import topology
from viewsculpt.round_profile import extract, proposals, replace
from viewsculpt.surface import conflicts

for t in ["Blue", "Banner", "Stone", "Plaque", "Aster", "Dune"]:
    p = root / t if (root / t / "base.glb").exists() else old / t
    m = Mesh.load(p / ("base.glb" if p.parent == root else "ship.glb"))
    vs = views(p)

    def err(m):
        return [int(x.sum()) for x in errors(m, vs)]

    print(t, topology(m.vertices, m.faces), err(m))
    for name, b, x, e, cut, whole in proposals(vs):
        if name != "front":
            continue
        if whole:
            obj = extract(x)
            q = Mesh((obj.vertices / 96).astype("f").astype(float), obj.faces)
        else:
            q = replace(m, 192, x, cut, 2.7)
        print(topology(q.vertices, q.faces), conflicts(q.vertices, q.faces)[1], err(q))
        if len(conflicts(q.vertices, q.faces)[0]):
            continue
        for i in [4, 3, 4]:
            q = project(q, b, steps=i, passes=3)
            print(err(q))
        break
