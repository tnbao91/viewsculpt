"""Demonstrate indistinguishable inputs and report center-depth errors."""

from PIL import ImageDraw, ImageFont
from planes73_cases import Image, Mesh, box, c, np, render, root
from planes73_metrics import save

render(
    "Closed",
    box([106, 122, 86], [7, -4, 9]),
    light=(0.48, 0.64, 0.59),
    tint=(115, 184, 212),
)
out = Image.new("RGB", (920, 474), "#101b28")
draw = ImageDraw.Draw(out)
font = ImageFont.load_default(size=16)
rows = []
for j, (tag, alt, angle) in enumerate(
    [("Crate", "Closed", "top"), ("Pocket", "Solid", "front")]
):
    paths = c.images(tag)
    same = [p.read_bytes() == c.images(alt)[k].read_bytes() for k, p in paths.items()]
    print(tag, alt, same)
    assert all(same)
    y = j * 237
    for i, (title, p) in enumerate(
        [
            ("Input", None),
            (tag, root / tag / "truth.glb"),
            (alt, root / alt / "truth.glb"),
            ("Audit .73.1", root / tag / "revised.glb"),
        ]
    ):
        draw.text((i * 230 + 8, y + 4), title, font=font)
        if p is None:
            img = Image.open(paths[angle])
            out.paste(img, (19, y + 28), img.getchannel("A"))
            continue
        z = Mesh.load(p).render(angle, 192)[0]
        if i == 1:
            ref = z
        rgb = np.where(
            np.isfinite(z[..., None]),
            (z[..., None] + 96) * [1.25, 1.5, 1.65],
            [16, 27, 40],
        )
        out.paste(
            Image.fromarray(rgb.clip(0, 255).astype("uint8")), (19 + i * 230, y + 28)
        )
        draw.text((i * 230 + 10, y + 211), f"z = {z[96, 96]:.1f} px", font=font)
        rows.append(
            dict(
                tag=tag,
                variant=title,
                view=angle,
                center=z[96, 96],
                error=abs(z[96, 96] - ref[96, 96]),
            )
        )
save(root / "release/ambiguity.csv", rows)
out.save(root / "release/ambiguity.png")
