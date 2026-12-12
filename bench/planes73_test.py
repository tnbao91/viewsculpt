import json
import sys

from planes73_cases import Mesh, c, root, tags
from planes73_relief import tags as relief
from planes73_trial import measure

from viewsculpt.planar import finish

for t in sys.argv[1:] or tags + relief:
    d = root / t
    if not (d / "standard.json").exists():
        continue
    m = Mesh.load(d / "standard.glb")
    vs = c.viewsculpt.prepare(c.images(t), 192, aligned=True)
    extra = json.loads((d / "standard.json").read_text())
    v, f, _, out = finish((m.vertices * 96, m.faces, None, extra), vs, 192)
    r = out["multiview"]
    print(t, r.get("selected"), r.get("plane_error"), r.get("planes"), flush=True)
    b = Mesh(v / 96, f)
    if r.get("planes"):
        b.save(d / "guarded.glb")
        ref = Mesh.load(d / "truth.glb")
        print(measure(ref, m).round(3), measure(ref, b).round(3), flush=True)
    if t in relief[:3] + ["Pocket", "Cap"]:
        print(
            "depth",
            *[round(x.render("front", 192)[0][96, 96], 2) for x in (m, b)],
            flush=True,
        )
