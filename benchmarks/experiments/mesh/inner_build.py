import sys

from arch_fixture import pics
from hidden_review import target as truth
from hidden_score import root as previous
from pigment_cases import images

import viewsculpt

root = previous.parent / "inner"

assert "/inner/final/isolate/" in viewsculpt.__file__
for tag in sys.argv[1:]:
    print(tag, flush=True)
    obj = truth(tag)
    data = images(obj, tag) if tag == "spot" else pics(obj)
    res = viewsculpt.reconstruct(
        data, aligned=True, size=192, fusion="clay", relative_color=tag == "spot"
    )
    res.save(root / "release" / f"{tag}.glb", unlit=tag == "spot")
    print(res.report.get("inner", "skipped"), flush=True)
