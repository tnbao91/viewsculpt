import base64
import io
import json
from pathlib import Path

from light83 import release
from PIL import Image, ImageDraw


def load(key):
    return json.loads((release / (key + ".json")).read_text())


rows = {}
for tag in ["base", "final"]:
    table = {**load(tag), **load(tag + "_blind")}
    for t, row in table.items():
        rows.setdefault(t, {})[tag] = row
        row["hold"] = load(tag + "_holdout").get(t)
        row["transfer"] = load(tag + "_transfer").get(t)
for t, row in rows.items():
    pics = [Image.open(release.parent / (t + k + ".webp")) for k in ["base", "final"]]
    im = Image.new("RGB", (224 * 6, 224))
    for i, (which, col) in enumerate([(1, 0), (1, 1), (0, 2), (1, 2), (0, 3), (1, 3)]):
        im.paste(pics[which].crop((224 * col, 0, 224 * (col + 1), 224)), (224 * i, 0))
    b = io.BytesIO()
    im.save(b, format="WEBP", quality=95)
    row["img"] = base64.b64encode(b.getvalue()).decode()
    row["pair"] = im


def sheet(names, name):
    pic = Image.new("RGB", (1344, 45 + 224 * len(names)), "#0f1925")
    d = ImageDraw.Draw(pic)
    for i, v in enumerate(
        ["Input", "Reference", "82.3", "83.1", "Error 82.3", "Error 83.1"]
    ):
        d.text((i * 224 + 10, 9), v, font_size=18)
    for i, t in enumerate(names):
        pic.paste(rows[t]["pair"], (0, 45 + i * 224))
        d.text((6, 45 + i * 224), t, font_size=14)
    pic.save(release / (name + ".png"))


sheet(["Pocket", "Dune", "Shelf82", "Deep"], "examples")
sheet(list(load("final_blind")), "blind")
for r in rows.values():
    r.pop("pair")
(release / "index.html").write_text(
    Path(__file__)
    .with_suffix(".html")
    .read_text()
    .replace("DATA_ROWS", json.dumps(rows))
)
