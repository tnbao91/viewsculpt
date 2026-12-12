"""Confirm changed outputs with a full reconstruction, including baseline selection."""

import json

from axis62_run import edge49_batch, size
from cues63_cases import images as source
from cues63_cases import root

import viewsculpt

edge49_batch.install()
print(viewsculpt.__file__, flush=True)
out = root / "verified"
for p in sorted(
    (root / "replay").glob("*/final.json"), key=lambda p: p.parent.name != "check-flat"
):
    if not json.loads(p.read_text())["multiview"].get("occluded", {}).get("accepted"):
        continue
    t = p.parent.name
    r = viewsculpt.reconstruct(source(t), size=size(t), aligned=True)
    file = out / f"{t}.glb"
    r.save(file)
    assert file.read_bytes() == (p.parent / "final.glb").read_bytes(), t
    print(t, "matched", flush=True)
