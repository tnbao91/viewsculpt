"""Validate the audit.19 artifacts and aggregate strictly paired novel angles."""

import csv
import json
import re
import zipfile
from pathlib import Path

import numpy as np
from groove_cases import out

folder = out / "release"
with zipfile.ZipFile(next(folder.glob("*.whl"))) as z:
    files = [
        f for f in Path("src/viewsculpt").glob("*") if f.suffix in (".py", ".swift")
    ]
    for f in files:
        assert z.read(str(f.relative_to("src"))) == f.read_bytes(), f
    print("Matched source files", len(files))
for u in re.findall(r"\]\((.*?)\)", (folder / "README.md").read_text()):
    if not u.startswith("https://"):
        assert (folder / u).exists(), u
scores = []
changed = []
reports = list(folder.glob("*-grooves.json"))
assert len(reports) == 16
for p in reports:
    tag = p.name.removesuffix("-grooves.json")
    info = json.loads(p.read_text())
    verify = json.loads((folder / f"{tag}-audit.19.json").read_text())
    assert verify["pairs"] == verify["meshlab_faces"] == 0
    with (folder / f"{tag}.csv").open() as f:
        rows = [x for x in csv.DictReader(f) if x["group"] == "novel"]
    assert len(rows) == 24
    for a, b in zip(rows[:12], rows[12:], strict=True):
        assert a["angle"] == b["angle"]
        diff = np.array(
            [
                float(a[k]) - float(b[k])
                for k in ("depth_mae", "normal_deg", "detail_mae", "iou")
            ]
        )
        if info["selected"]:
            scores.append(diff)
        else:
            assert not diff.any()
    if info["selected"]:
        changed.append(tag)
print("Cases", len(reports), "changed", sorted(changed))
print(
    "Angles improved (depth, normals, detail, mask)",
    (np.array(scores) * [1, 1, 1, -1] > 0).sum(0),
    "of",
    len(scores),
)
