import json

from solid80 import Mesh, old, root, tags, views

from viewsculpt.round_profile import refine

for t in tags:
    p = old / t
    q, info = refine(Mesh.load(p / "ship.glb"), views(p))
    print(t, info, flush=True)
    dst = root / t
    if info:
        q.save(dst / "ship.glb")
    (dst / "ship.json").write_text(json.dumps({"links": {"profile": info}}))
