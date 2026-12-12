import base64
import io
import json

import numpy as np
from oblique_audit import angles
from PIL import Image, ImageDraw
from rim82 import Mesh, dst, folder, previous, release, spec
from rim82_cases import variants
from rim82_hold import extra
from rim82_sealed import sealed
from solid80_render import draw, heat
from transfer_review import yaws

from viewsculpt.round_profile import matrix


def encode(a):
    out = io.BytesIO()
    a.save(out, format="WEBP", quality=92)
    return base64.b64encode(out.getvalue()).decode()


def profile(obj, yaw, pitch):
    m = Mesh(obj.vertices @ matrix(*np.deg2rad([yaw, pitch])), obj.faces)
    z = m.render("front", 192)[0]
    a = np.isfinite(z)
    top = np.flatnonzero(a.any(1))[0]
    end = top + 10 + np.flatnonzero(a[top + 10 :].sum(1) < a.sum(1).max() * 0.4)[0]
    y = (top + end) // 2
    return [round(float(x), 2) if np.isfinite(x) else None for x in z[y]]


data = {}
cams = angles + [(k, 0) for k in yaws]
n = 224
examples = ["Dune", "Deep", "Mist82", "Ramp82"]
sheet = Image.new("RGB", (n * 5, 4 * n + 40), "#0f1925")
d = ImageDraw.Draw(sheet)
for j, t in enumerate(["Reference", "81.3", "82.3", "Error 81.3", "Error 82.3"]):
    d.text((j * n + 8, 9), t, font_size=16)
for group in ("pilot", "variants", "hold", "sealed"):
    data.update(json.loads((release / (group + ".json")).read_text()))
for t, row in data.items():
    yaw, pitch = (
        (spec[t], 0) if t in spec else {**variants, **extra, **sealed}[t][0][5:3:-1]
    )
    paths = [
        folder(t) / "truth.glb",
        previous / (t + "new.glb") if t in spec else dst / (t + "old.glb"),
        dst / (t + "new.glb"),
    ]
    models = [Mesh.load(p) for p in paths]
    row["depths"] = [profile(m, yaw, pitch) for m in models]
    row["input"] = encode(Image.open(folder(t) / "front.png"))
    image = Image.new("RGB", (5 * n, n * 12))
    for j, cam in enumerate(cams):
        (a, z), (b, u), (c, v) = [draw(m, *cam, n) for m in models]
        for i, pic in enumerate((a, b, c, heat(z, u), heat(z, v))):
            image.paste(pic, (i * n, j * n))
        if t in examples and j == 0:
            y = 40 + n * examples.index(t)
            sheet.paste(image.crop((0, 0, 5 * n, n)), (0, y))
            d.text((4, y), t, font_size=14)
    row["image"] = encode(image)
    print(t, flush=True)
sheet.save(release / "comparison.png")
template = (__import__("pathlib").Path(__file__).with_suffix(".html")).read_text()
(release / "index.html").write_text(
    template.replace("DATA_ROWS", json.dumps(data)).replace("CAMERAS", json.dumps(cams))
)
