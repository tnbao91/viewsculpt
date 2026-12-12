import base64
import io
import json
from pathlib import Path

from link78_score import reference
from parallax85_scores import groups, old, release
from PIL import Image, ImageDraw
from solid80_render import draw, heat

from viewsculpt import Mesh


def encode(im):
    buf = io.BytesIO()
    im.save(buf, format="WEBP", quality=94)
    return base64.b64encode(buf.getvalue()).decode()


def strip(images):
    w, h = images[0].size
    out = Image.new("RGB", (w * len(images), h))
    for i, im in enumerate(images):
        out.paste(im, (w * i, 0))
    return out


variants = {
    "holdout": ("control", "holdout"),
    "cpu": ("final", "smooth"),
    "turn": ("raw", "smooth_turn"),
    "archive": ("old", "smooth_archive"),
    "fresh": ("baseline", "smooth_new"),
}


def one(t, group, a, b):
    if group in ("development", "prior"):
        before = old.release.parent / (t + "top.webp")
    else:
        before = release.parent / (
            t + ("final" if group == "model" else "base") + ".webp"
        )
    after = release.parent / (
        t + {"prior": "prior", "model": "moge"}.get(group, "final") + ".webp"
    )
    if group in variants:
        before, after = [
            release.parent / (t + version + ".webp") for version in variants[group]
        ]
    pics = [Image.open(before), Image.open(after)]
    pair = strip(
        [
            pics[i].crop((224 * j, 0, 224 * (j + 1), 224))
            for i, j in [(1, 0), (1, 1), (0, 2), (1, 2), (0, 3), (1, 3)]
        ]
    )
    row = dict(
        tag=t.removeprefix("parallax85_"),
        group=group,
        before=a,
        after=b,
        pic=encode(pair),
    )
    glb = release / (row["tag"] + ".glb")
    if group in ("blind", "cpu", "fresh") and glb.is_file():
        ref = Mesh.load(
            reference(t + "-base")
            if group == "cpu"
            else release.parent / row["tag"] / "truth.glb"
        )
        result = Mesh.load(glb)
        row["frames"] = []
        for angle in range(-90, 91, 10):
            p, x = draw(ref, angle, 20, 290)
            q, y = draw(result, angle, 20, 290)
            row["frames"].append(encode(strip([p, q, heat(x, y)])))
    return row, pair


tables = groups()
rows = []
for group in [
    "cpu",
    "holdout",
    "fresh",
    "archive",
    "turn",
    "model",
    "blind",
    "development",
    "prior",
]:
    a, b = tables[group]
    assert a.keys() == b.keys()
    keys = list(b)
    if group == "development":
        keys.sort(key=lambda t: b[t]["depth_mae"] - a[t]["depth_mae"])
    title = ["CPU", "MoGe"] if group == "model" else ["84.3", "85"]
    if group in variants:
        title = ["85", "85.3"]
    im = Image.new("RGB", (1344, 48 + 224 * min(9, len(keys))), "#0f1925")
    d = ImageDraw.Draw(im)
    for j, s in enumerate(
        ["Input", "Reference", *title, *["Error " + k for k in title]]
    ):
        d.text((j * 224 + 12, 10), s, font_size=18)
    for i, t in enumerate(keys):
        row, pic = one(t, group, a[t], b[t])
        rows.append(row)
        if i < 9:
            im.paste(pic, (0, 48 + 224 * i))
            d.text((5, 48 + 224 * i), row["tag"], font_size=14)
    if group != "prior":
        im.save(release / (group + ".png"))
(release / "index.html").write_text(
    Path(__file__).with_suffix(".html").read_text().replace("ROWS85", json.dumps(rows))
)
