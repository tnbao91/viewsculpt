from planes73_cases import Mesh, c, np, root, tags
from planes73_metrics import metrics, save
from planes73_relief import tags as relief
from planes73_screen import archive
from planes73_transfer import cases

from viewsculpt.planar import planes

assert len({(root / t).stat().st_ino for t in tags + cases + relief}) == len(
    tags + cases + relief
)
for t in ["Radio", "arch-radio"]:
    d = root / t
    ref = Mesh.load(d / "truth.glb")
    vs = c.viewsculpt.prepare(c.images(t), 192, aligned=True)
    print(
        t,
        [
            np.count_nonzero(v.mask ^ np.isfinite(ref.render(v.name, 192)[0]))
            for v in vs
        ],
        flush=True,
    )
    save(d / "standard-facets.csv", metrics(t, "standard"))
count = 0
for i, (t, d, vs) in enumerate(archive(), 1):
    _, info = planes(Mesh.load(d / "final.glb"), vs)
    if info:
        print(t, info, flush=True)
        count += 1
print("archive", i, count, flush=True)
