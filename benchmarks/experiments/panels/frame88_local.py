import json
from pathlib import Path

import numpy as np
from link78_score import reference
from PIL import Image, ImageDraw, ImageFont
from solid80_render import draw, heat

from viewsculpt import Mesh

d = Path("audit/frame88/release")
captions = ["Reference", "87.3", "88", "Error 87.3", "Error 88"]
im = Image.new("RGB", (1400, 40 + 4 * 315), "#0f1925")
pen = ImageDraw.Draw(im)
font = ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial Bold.ttf", 20)
for i, s in enumerate(captions):
    pen.text(
        (280 * i + 16, 9),
        s,
        font=font,
        fill=["#97dbff", "#ffc97c", "#70e9c4", "#ffc97c", "#70e9c4"][i],
    )
out = {}
for i, t in enumerate(["SheenChair", "SheenChairYaw"]):
    ms = [
        Mesh.load(reference(t + "-base")),
        Mesh.load(Path("audit/round87/release") / (t + "-final.glb")),
        Mesh.load(d / (t + "-final.glb")),
    ]
    depths = [95.5 + m.render("bottom", 192)[0][::-1] for m in ms]
    for j, (yaw, pitch) in enumerate([(0, -90), (-21, -26)]):
        row = 40 + (2 * i + j) * 315
        pen.rectangle((0, row, 1400, row + 34), "#1c3043")
        pen.text(
            (14, row + 5),
            f"{t}    /    yaw {yaw}°   pitch {pitch}°",
            fill="white",
            font=font,
        )
        (a, x), (b, y), (c, z) = [draw(m, yaw, pitch, 280) for m in ms]
        for col, pic in enumerate([a, b, c, heat(x, y), heat(x, z)]):
            im.paste(pic, (280 * col, row + 35))
    for name, z in zip(captions, depths):
        truth = depths[0]
        valid = np.isfinite(truth) & np.isfinite(z)
        r = dict(mae=float(abs(z[valid] - truth[valid]).mean()))
        if i == 0:
            for section, sl in [
                ("core", np.s_[78:110, 61:131]),
                ("rear", np.s_[66:71, 61:131]),
                ("front", np.s_[115:119, 61:131]),
                ("lip", np.s_[52:58, 61:131]),
            ]:
                r[section] = [
                    float(np.median(z[sl])),
                    float(abs(z[sl] - truth[sl]).mean()),
                ]
        out.setdefault(t, {})[name] = r
print(json.dumps(out, indent=1))
(d / "bottom.json").write_text(json.dumps(out, indent=2))
im.save(d / "bottom.png")
im.thumbnail((760, 760))
im.save(d.parent / "preview.png")
