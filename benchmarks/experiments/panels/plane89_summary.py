"""Consolidate the final batch without repeating reconstruction."""

import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image, ImageDraw, ImageFont

d = Path("audit/plane89/release")


def read(k):
    return json.loads((d / (k + "_external.json")).read_text())


old = (
    json.loads(Path("audit/frame88/release/scores.json").read_text())["88"]
    | read("base")
    | read("old89")
)
new = read("verified") | read("new89")
assert len(new) == 23
with ZipFile(next(d.glob("*.whl"))) as z:
    for f in Path("src/viewsculpt").glob("*.py"):
        assert z.read("viewsculpt/" + f.name) == f.read_bytes()
(d / "scores.json").write_text(
    json.dumps({"88": {k: old[k] for k in new}, "89": new}, indent=2)
)
rows = []
for t, v in new.items():
    a = old[t]
    diff = np.array(v["views"]) - a["views"]
    rows.append(diff)
    print(
        t,
        round(a["depth_mae"], 3),
        round(v["depth_mae"], 3),
        round(v["normal_deg"] - a["normal_deg"], 2),
        round(v["iou"] - a["iou"], 4),
        sum(diff > 0.001),
    )
diff = np.stack(rows)
print(
    "better,worse,views worse,conflicts",
    sum(diff.mean(1) < -0.001),
    sum(diff.mean(1) > 0.001),
    (diff > 0.001).sum(),
    sum(v["conflicts"] for v in new.values()),
)


def sheet(keys, file):
    im = Image.new("RGB", (1120, 44 + 258 * len(keys)), "#0f1925")
    pen = ImageDraw.Draw(im)
    font = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial Bold.ttf", 19)
    for i, t in enumerate(["Reference", "88", "89", "Error 88", "Error 89"]):
        pen.text(
            (224 * i + 16, 9),
            t,
            font=font,
            fill=["#98d1ff", "#ffc985", "#6be5ca", "#ffc985", "#6be5ca"][i],
        )
    for j, k in enumerate(keys):
        y = 44 + j * 258
        pen.rectangle((0, y, 1120, y + 33), "#1c3043")
        pen.text(
            (16, y + 5),
            k.split("_")[-1]
            + f"    /    MAE    {old[k]['depth_mae']:.2f} → {new[k]['depth_mae']:.2f} px    /    IoU    {old[k]['iou']:.3f} → {new[k]['iou']:.3f}",
            font=font,
            fill="white",
        )
        a, b = (
            "old89" if k in read("old89") else "base",
            "new89" if k in read("new89") else "verified",
        )
        for i, (tag, col) in enumerate([(a, 1), (a, 2), (b, 2), (a, 3), (b, 3)]):
            tile = Image.open(d.parent / (k + tag + ".webp")).crop(
                (224 * col, 0, 224 * (col + 1), 224)
            )
            im.paste(tile, (224 * i, y + 34))
    im.save(d / (file + ".png"))
    im.thumbnail((650, 800))
    im.save(d.parent / (file + ".png"))


sheet(
    [
        "frame88_SlimOpen",
        "frame88_SlimClosed",
        "frame88_Arch",
        "plane89_Ramp",
        "plane89_Tray",
    ],
    "comparison",
)
sheet(list(read("new89")), "holdout")
