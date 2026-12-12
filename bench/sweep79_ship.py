import shutil

from sweep79_blind import c, fresh, root
from sweep79_score import order

from viewsculpt import Mesh, prepare
from viewsculpt.footprint_pair import repair

c.root = root
c.edge49_batch.install()
print(c.viewsculpt.__file__, flush=True)
for t in [*fresh, "Tilted", "Screen", "Slant-base"]:
    print(t, flush=True)
    opts = dict(model=None, check_surface=True) if t in fresh else {}
    r = c.viewsculpt.reconstruct(c.images(t), aligned=True, size=192, **opts)
    r.save(root / t / "ship.glb")
    print(r.report.get("links"), flush=True)
for t in order:
    if t in ("Tilted", "Screen", "Slant-base"):
        continue
    p = root / t
    m = Mesh.load(p / "final.glb")
    q, info = repair(m, prepare(c.images(t), 192, aligned=True))
    assert q is m and not info["selected"]
    print(t, "unchanged")
    for suffix in [".glb", ".json"]:
        shutil.copy(p / ("final" + suffix), p / ("ship" + suffix))
