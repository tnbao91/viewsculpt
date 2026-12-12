"""Package metadata, validation renders and the side-by-side audit viewer."""

import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from frame88 import release as d
from PIL import Image, ImageDraw, ImageFont


def data(k):
    return json.loads((d / (k + "_external.json")).read_text())


prior = Path("audit/round87/release")
before = (
    json.loads((prior / "scores.json").read_text())["87.3"]
    | data("base")
    | data("baseline")
)
current = data("final") | data("tilt") | data("validation")
assert before.keys() == current.keys() and len(current) == 54
with ZipFile(next(d.glob("*.whl"))) as z:
    for p in Path("src/viewsculpt").glob("*.py"):
        assert z.read("viewsculpt/" + p.name) == p.read_bytes()
(d / "scores.json").write_text(json.dumps({"87.3": before, "88": current}, indent=2))


def sheet():
    rows = list(data("validation"))
    im = Image.new("RGB", (1120, 41 + 258 * len(rows)), "#0f1925")
    pen = ImageDraw.Draw(im)
    font = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial Bold.ttf", 18)
    for i, t in enumerate(["Reference", "87.3", "88", "Error 87.3", "Error 88"]):
        pen.text(
            (224 * i + 16, 9),
            t,
            font=font,
            fill=["#98d1ff", "#ffc985", "#6be5ca", "#ffc985", "#6be5ca"][i],
        )
    for j, k in enumerate(rows):
        y = 41 + j * 258
        pen.rectangle((0, y, 1120, y + 33), "#1c3043")
        pen.text(
            (16, y + 5),
            k.split("_")[-1]
            + f"    /    MAE    {before[k]['depth_mae']:.2f} → {current[k]['depth_mae']:.2f} px    /    IoU    {before[k]['iou']:.3f} → {current[k]['iou']:.3f}",
            font=font,
            fill="white",
        )
        for i, (tag, col) in enumerate(
            [
                ("baseline", 1),
                ("baseline", 2),
                ("validation", 2),
                ("baseline", 3),
                ("validation", 3),
            ]
        ):
            tile = Image.open(d.parent / (k + tag + ".webp")).crop(
                (224 * col, 0, 224 * (col + 1), 224)
            )
            im.paste(tile, (224 * i, y + 34))
    im.save(d / "validation.png")


sheet()
for p in (d / "views").glob("*.webp"):
    with Image.open(p) as im:
        assert im.size == (1248, 416)
        im.load()
assert len(list((d / "views").glob("*.webp"))) == 384
diffs = []
rows = ""
for name in list(data("validation")) + [
    k for k in current if k not in data("validation")
]:
    a, b = before[name], current[name]
    delta = np.array(b["views"]) - a["views"]
    diffs.append(delta)
    cells = "".join(
        f"<td>{a[k]:.3f} → {b[k]:.3f}" for k in ["depth_mae", "iou", "normal_deg"]
    )
    decision = (
        "Có" if (b["selection"].get("paired_posts") or {}).get("underframe") else "—"
    )
    rows += f"<tr><td>{name.split('_')[-1]}{cells}<td>{decision}<td>{sum(delta > 0.001)}</tr>"
    if abs(delta.mean()) > 0.001:
        print(
            name,
            round(delta.mean(), 3),
            round(b["normal_deg"] - a["normal_deg"], 2),
            sum(delta > 0.001),
            decision,
        )
diff = np.stack(diffs)
print(
    "better, worse, views worse, max loss, conflicts",
    sum(diff.mean(1) < -0.001),
    sum(diff.mean(1) > 0.001),
    (diff > 0.001).sum(),
    diff.max(),
    sum(v["conflicts"] for v in current.values()),
)
print(
    "fresh views",
    [
        (
            k,
            round(
                np.mean(
                    [v["depth_mae"] for name, v in data(k).items() if "Yaw" in name]
                ),
                3,
            ),
        )
        for k in ["baseline", "validation"]
    ],
)
html = Path(__file__).with_name("frame88.html").read_text()
(d / "index.html").write_text(html.replace("<!--rows-->", rows))
