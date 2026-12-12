import json
import sys

from arch_cases import case, folder
from freeform import review, samples, verify

from viewsculpt.arches import refine

for tag in sys.argv[1:]:
    ref, vs, m = case(tag)
    obj, info = refine(m, vs)
    print(tag, info, flush=True)
    (folder / f"{tag}.json").write_text(json.dumps(info, indent=2, allow_nan=False))
    if info["selected"]:
        print(tag, verify(obj, None), review(obj, dict(samples(ref))), flush=True)
        obj.save(folder / f"{tag}-new.glb")
    else:
        assert obj is m
