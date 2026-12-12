"""Inspect absolute depth and central profiles in the five-view coordinate frame."""

import numpy as np
from band_unseen import Mesh, dst, model
from PIL import Image, ImageDraw, ImageFont

page = Image.new("RGB", (1000, 435), "#101823")
dr = ImageDraw.Draw(page)
font = ImageFont.load_default(size=19)
dr.text(
    (18, 12), "Central section   /   depth in input pixels", font=font, fill="white"
)
dr.text((650, 12), "Target", font=font, fill="#69e6d1")
dr.text((810, 12), "Audit.33", font=font, fill="#ff9e75")
for i, tag in enumerate(["planter", "tripod", "cabinet"]):
    a = model(tag)
    b = Mesh.load(dst / f"{tag}.glb")
    for view in ["top", "bottom", "front", "back", "left", "right"]:
        x = a.render(view, 192)[0]
        y = b.render(view, 192)[0]
        v = np.isfinite(x) & np.isfinite(y)
        err = abs(x[v] - y[v])
        print(
            tag,
            view,
            "mae p95 max center",
            np.round(
                [err.mean(), np.percentile(err, 95), err.max(), x[96, 96], y[96, 96]], 2
            ),
        )
        if i >= 2 or view not in ["top", "bottom"]:
            continue
        cx = 250 + i * 500
        if view == "top":
            dr.text((cx - 220, 60), tag.upper(), font=font, fill="white")
            dr.text(
                (cx - 66, 60),
                f"Center error  {y[96, 96] - x[96, 96]:.2f} px",
                font=font,
                fill="#ffc5a9",
            )
            for tick in range(-30, 51, 10):
                h = 260 - tick * 3
                dr.line([(cx - 205, h), (cx + 205, h)], fill="#283849")
                dr.text((cx - 246, h - 9), str(tick), font=font, fill="#afbbcd")
        for z, color in [(x, "#69e6d1"), (y, "#ff9e75")]:
            line = z[96] if view == "top" else -z[95]
            pts = [
                (cx + (j - 95.5) * 3, 260 - h * 3)
                for j, h in enumerate(line)
                if np.isfinite(h) and h >= -44
            ]
            dr.line(pts, fill=color, width=3)
dr.text(
    (28, 400),
    "Upper and lower visible envelopes through the center of each bowl",
    font=font,
    fill="#afbbcd",
)
page.save(dst / "profiles.png")
