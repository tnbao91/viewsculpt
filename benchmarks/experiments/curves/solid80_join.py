import json

from solid80 import Mesh, root, views
from solid80_score import alltags, paths

from viewsculpt.round_profile import refine

for t in alltags:
    p = root / t
    if not json.loads((p / "ship.json").read_text()).get("links", {}).get("profile"):
        continue
    truth, base, old = paths(t)
    if json.loads((p / "ship.json").read_text())["links"]["profile"]["whole"]:
        continue
    q, info = refine(Mesh.load(base), views(truth.parent))
    print(t, info, flush=True)
    if info:
        q.save(p / "join.glb")
