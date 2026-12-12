import base64
import io
import json
from pathlib import Path

from PIL import Image, ImageDraw
from solid80_render import draw, heat
from stereo84 import release, src

from viewsculpt import Mesh


def load(key):
    return json.loads((release / (key + ".json")).read_text())


rows = {}
for tag in ["base", "final"]:
    path = src if tag == "base" else release
    table = json.loads(
        (path / ("final.json" if tag == "base" else "top.json")).read_text()
    )
    if tag == "base":
        table.update(json.loads((src / "final_blind.json").read_text()))
    for group in ("_blind", "_unseen", "_independent", "_validation"):
        table.update(load(("base" if tag == "base" else "top") + group))
    for t, row in table.items():
        rows.setdefault(t, {})[tag] = row
        for key, filename in [("hold", "holdout"), ("transfer", "transfer")]:
            row[key] = json.loads(
                (
                    path
                    / (("final_" if tag == "base" else "wall_") + filename + ".json")
                ).read_text()
            ).get(t)
for t, row in rows.items():
    before = (
        release.parent / (t + "base.webp")
        if t in load("top_blind")
        or t in load("top_unseen")
        or t in load("top_independent")
        or t in load("top_validation")
        else src.parent / (t + "final.webp")
    )
    pics = [Image.open(before), Image.open(release.parent / (t + "top.webp"))]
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
        ["Input", "Reference", "83.1", "84.3", "Error 83.1", "Error 84.3"]
    ):
        d.text((i * 224 + 10, 9), v, font_size=18)
    for i, t in enumerate(names):
        pic.paste(rows[t]["pair"], (0, 45 + i * 224))
        d.text((6, 45 + i * 224), t, font_size=14)
    pic.save(release / (name + ".png"))


sheet(["Quartz", "Vault", "Cut", "Raised82"], "examples")
sheet(list(load("top_blind")), "blind")
sheet(list(load("top_unseen")), "unseen")
sheet(list(load("top_independent")), "independent")


sheet(list(load("top_validation")), "validation")
for t in load("top_independent") | load("top_validation"):
    ref = Mesh.load(release.parent / t / "truth.glb")
    actual = Mesh.load(release / (t + ".glb"))
    frames = []
    for angle in range(-90, 91, 10):
        a, x = draw(ref, angle, 18, 288)
        b, y = draw(actual, angle, 18, 288)
        buf = io.BytesIO()
        frame = Image.new("RGB", (864, 288))
        for j, part in enumerate((a, b, heat(x, y))):
            frame.paste(part, (j * 288, 0))
        frame.save(buf, format="WEBP", quality=91)
        frames.append(base64.b64encode(buf.getvalue()).decode())
    rows[t]["frames"] = frames
for r in rows.values():
    r.pop("pair")
(release / "index.html").write_text(
    Path(__file__)
    .with_suffix(".html")
    .read_text()
    .replace("DATA_ROWS", json.dumps(rows))
)
