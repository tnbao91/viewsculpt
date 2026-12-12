"""Replay the only new decision on all .68 records outside full reruns."""

import json

from rings68_cases import images, root

from viewsculpt import prepare
from viewsculpt.revolution import profile
from viewsculpt.vessel import frustum, lathe
from viewsculpt.vessel_refine import refine

for p in sorted(root.glob("*/final.json")):
    t = p.parent.name
    if t in ("unequal", "rim-only"):
        continue
    info = json.loads(p.read_text())["multiview"]["radial"]["vessel"]
    if not info.get("inner") or info.get("faceted"):
        print(t, "not triggered", flush=True)
        continue
    vs = prepare(images(t), 192, aligned=True)
    result = refine(vs, frustum(profile(vs)[1]), info, lathe)
    print(t, "unchanged" if result is None else result[1], flush=True)
