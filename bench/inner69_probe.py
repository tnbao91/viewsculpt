import json

from inner69_cases import base, fresh, root, source

from viewsculpt import prepare
from viewsculpt.revolution import profile
from viewsculpt.vessel import frustum, lathe
from viewsculpt.vessel_refine import refine

base.root = root
for t in fresh:
    vs = prepare(source(t), 192, aligned=True)
    initial = json.loads((root / t / "standard.json").read_text())["multiview"][
        "radial"
    ]["vessel"]
    o = refine(vs, frustum(profile(vs)[1]), initial, lathe)
    print(t, o and o[1], flush=True)
