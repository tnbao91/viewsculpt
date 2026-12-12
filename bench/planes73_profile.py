"""Inspect a middle scanline of recessed and raised details at original scale."""

from PIL import ImageDraw, ImageFont
from planes73_bevel import estimate
from planes73_cases import Image, Mesh, c, root
from planes73_metrics import save

rows = []
sensitivity = []
out = Image.new("RGB", (1100, 720), "#101b28")
draw = ImageDraw.Draw(out)
font = ImageFont.load_default(size=18)
small = ImageFont.load_default(size=15)
colors = ["#75efd4", "#ffba66", "#be9fff", "#59baff"]
for i, (label, color) in enumerate(
    zip(["Reference", ".72", ".73.1", "Calibrated trial"], colors)
):
    draw.text((36 + i * 252, 10), label, font=font, fill=color)
for j, tag in enumerate(["Inset", "Raised", "Pocket", "Solid"]):
    p = root / tag
    vs = c.viewsculpt.prepare(c.images(tag), 192, aligned=True)
    front = next(v for v in vs if v.name == "front")
    y0 = 45 + 164 * j
    draw.text((20, y0), tag, font=font, fill="white")
    for dy in [-6, -3, 0, 3, 6]:
        y = y0 + 82 - 10 * dy
        draw.line((120, y, 1050, y), fill="#314258")
        draw.text((72, y - 6), str(dy), font=small)
    for i, k in enumerate(["truth", "standard", "revised", "bevel"]):
        if not (p / (k + ".glb")).exists():
            continue
        m = Mesh.load(p / (k + ".glb"))
        z = m.render("front", 192)[0][96, 44:148] - 30
        rows.append(dict(tag=tag, mode=k, center=z[52], min=z.min(), max=z.max()))
        draw.line(
            [(120 + 9 * x, float(y0 + 82 - 10 * h)) for x, h in enumerate(z)],
            fill=colors[i],
            width=5 - i,
        )
    for ambient in [0.1, 0.2, 0.28 / (0.28 + 0.7 * 0.66), 0.5, 0.6]:
        for light in [-1, 1]:
            sol = estimate(front.rgb, front.mask, ambient, light)
            sensitivity.append(
                dict(
                    tag=tag,
                    ambient=ambient,
                    light_x=light,
                    height=sol[-1] if sol else None,
                )
            )
draw.text(
    (40, 698),
    "Midline   /   Signed height in pixels   /   Negative = recess",
    font=small,
)
out.save(root / "release/profile.png")
save(root / "release/profile.csv", rows)
save(root / "release/sensitivity.csv", sensitivity)
