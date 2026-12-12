"""Plot recovered depth cross sections from the GLBs, in pixel units."""

import numpy as np
from fixtures import OUT, N
from PIL import Image, ImageDraw

from viewsculpt import Mesh

canvas = Image.new("RGB", (1130, 790), "#f6f8f9")
d = ImageDraw.Draw(canvas)
d.text((45, 22), "ViewSculpt   /   Depth profiles", font_size=27, fill="#183049")
colors = ["#243446", "#dd6335", "#008278"]
for j, key in enumerate(["Reference", "Single view", "Three views"]):
    x = 490 + 205 * j
    d.line((x, 42, x + 36, 42), fill=colors[j], width=4)
    d.text((x + 45, 30), key, font_size=20, fill="#243446")
a = (np.arange(N) - (N - 1) / 2) * 2 / N
for i, (tag, y, x0, x1, title) in enumerate(
    [
        ("seal", 0, -0.8, 0.8, "Disc   /   centre section"),
        ("panel", 0.09, -0.72, 0.72, "Panel   /   inset and curved groove"),
        ("frozen", 0.1, -0.74, 0.74, "Light from below   /   deep pocket"),
    ]
):
    row = int(np.argmin(abs(a - y)))
    top = 88 + i * 231
    d.rounded_rectangle((32, top - 12, 1093, top + 208), 14, "white")
    d.text((70, top), title, font_size=19, fill="#22384f")
    for level in [0, 5, 10, 15, 20, 25]:
        py = top + 55 + level * 5.35
        d.line((94, py, 1050, py), fill="#dbe2e9")
        d.text((52, py - 9), str(level), font_size=14, fill="#314257")
    for j, key in enumerate(["truth", "one", "three"]):
        z = Mesh.load(OUT / tag / (key + ".glb")).render(size=N)[0][row]
        include = (a > x0) & (a < x1) & np.isfinite(z)
        base = (
            ((abs(a) > 0.715) & (abs(a) < 0.78))
            if tag == "seal"
            else ((abs(a) < 0.04) if tag == "panel" else ((a > 0.075) & (a < 0.13)))
        )
        height = np.median(z[base]) - z[include]
        d.line(
            list(
                zip(
                    94 + (a[include] - x0) / (x1 - x0) * 956,
                    top + 55 + np.clip(height, -4, 27) * 5.35,
                )
            ),
            fill=colors[j],
            width=3,
        )
d.text(
    (42, 770),
    "Depth in orthographic pixels relative to the local top surface. Downward = deeper.",
    font_size=15,
    fill="#425469",
)
(OUT.parent / "reports").mkdir(parents=True, exist_ok=True)
canvas.save(OUT.parent / "reports/sections.png")
