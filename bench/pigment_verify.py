"""Check paired geometry measurements, package contents, links and CLI parity."""

import csv
import json
import re
import zipfile
from pathlib import Path

import numpy as np
from pigment_cases import Mesh, out, verify

from viewsculpt import __file__ as pkg

folder = out / "release"
assert "/pigment-final/isolate/" in pkg
with zipfile.ZipFile(next(folder.glob("*.whl"))) as z:
    files = [
        p for p in Path("src/viewsculpt").glob("*") if p.suffix in (".py", ".swift")
    ]
    for p in files:
        assert (
            p.read_bytes()
            == z.read(str(p.relative_to("src")))
            == (Path(pkg).parent / p.name).read_bytes()
        ), p
    print("source files", len(files))
for path in re.findall(r"\]\((.*?)\)", (folder / "README.md").read_text()):
    assert path.startswith("https://") or (folder / path).exists(), path
for group in ["stress", "challenge"]:
    r = list(csv.DictReader((out / f"{group}.csv").open()))
    diff = np.array([float(i["after"]) - float(i["before"]) for i in r])
    print(
        group,
        len(r),
        int((diff < 0).sum()),
        int((diff == 0).sum()),
        int((diff > 0).sum()),
    )
a, b = [Mesh.load(folder / p) for p in ["orb-cli.glb", "orb-unlit.glb"]]
print("cli", verify(a, None))
assert np.array_equal(a.faces, b.faces) and np.array_equal(a.vertices, b.vertices)
assert abs(a.colors.astype(float) - b.colors).max() <= 1
for tag in ["stripe", "rib", "orb", "panel", "spot", "stripe-soft", "orb-soft"]:
    rows = list(csv.DictReader((folder / f"{tag}.csv").open()))
    wins = []
    for x, y in zip(rows[:17], rows[17:], strict=True):
        assert x["angle"] == y["angle"] and x["group"] == y["group"]
        if x["group"] == "novel":
            wins.append(
                [
                    float(x[k]) - float(y[k])
                    for k in ["depth_mae", "normal_deg", "detail_mae", "iou"]
                ]
            )
    assert len(wins) == 12
    print(tag, (np.array(wins) * [1, 1, 1, -1] > 0).sum(0), end=" ")
    for v in ["19", "20"]:
        stats = json.loads((folder / f"{tag}-audit.{v}.json").read_text())
        assert stats["pairs"] == stats["meshlab_faces"] == 0
        print(
            np.round(
                [stats[k] for k in ["depth_mae", "normal_deg", "distance", "iou"]], 4
            ),
            end=" ",
        )
    print()
