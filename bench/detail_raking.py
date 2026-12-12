"""Re-render GLBs at 384 px with illumination from the opposite side."""

import sys

import numpy as np
from detail_review import Mesh, out, reference, root
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import binary_erosion


def panel(tag, angle):
    m = reference(tag)
    p = out / f"replay-{tag}.glb"
    if not p.exists():
        p = root / f"detail-{tag}.glb"
    old = Mesh.load(root / f"pairs-{tag}.glb")
    new = Mesh.load(p)
    render_panel(tag, angle, m, old, new, out, ["audit.16", "audit.17"])


def render_panel(tag, angle, m, old, new, out, versions):
    n = 384
    chart = Image.new("RGB", (3 * n, 2 * n + 70), "#182029")
    draw = ImageDraw.Draw(chart)
    font = ImageFont.load_default(size=17)
    for i, (name, obj) in enumerate(
        zip(["Reference", *versions], [m, old, new], strict=True)
    ):
        z, g = obj.render(angle, n)
        mask = np.isfinite(z)
        color = np.clip(
            52 + 192 * np.maximum(g @ np.array([0.78, 0.42, 0.46]), 0), 0, 255
        )
        img = np.where(
            mask[:, :, None],
            color[:, :, None] * np.array([1, 0.99, 0.96]),
            [24, 32, 41],
        )
        chart.paste(Image.fromarray(img.astype("uint8")), (i * n, 34))
        draw.text(
            (i * n + 16, 10), f"{name}   /   {angle} deg", font=font, fill="white"
        )
        if not i:
            target = g
            valid = mask
            gray = color
            draw.text((20, n + 78), "Normal error", font=font, fill="white")
            for j, (label, c) in enumerate(
                [
                    ("0 deg", [35, 61, 85]),
                    ("5 deg", [46, 153, 161]),
                    ("10 deg", [243, 186, 87]),
                    ("20+ deg", [239, 83, 80]),
                    ("Missing", [255, 115, 200]),
                    ("Extra", [95, 219, 255]),
                ]
            ):
                y = n + 125 + j * 35
                draw.rectangle((20, y, 40, y + 20), fill=tuple(c))
                draw.text((56, y), label, font=font, fill="white")
            continue
        diff = np.degrees(np.arccos(np.clip((target * g).sum(2), -1, 1)))
        ok = binary_erosion(valid & mask, iterations=4)
        heat = np.stack(
            [
                np.interp(diff, [0, 5, 10, 20], c)
                for c in [[35, 46, 243, 239], [61, 153, 186, 83], [85, 161, 87, 80]]
            ],
            2,
        )
        heat[~(valid | mask)] = [24, 32, 41]
        heat[valid & ~mask] = [255, 115, 200]
        heat[~valid & mask] = [95, 219, 255]
        chart.paste(Image.fromarray(heat.astype("uint8")), (i * n, n + 69))
        draw.text(
            (i * n + 16, n + 44),
            f"Mean {diff[ok].mean():.2f} deg   /   P95 {np.percentile(diff[ok], 95):.2f} deg",
            font=font,
            fill="white",
        )
        print(
            tag,
            name,
            angle,
            diff[ok].mean(),
            np.percentile(diff[ok], 95),
            abs(gray - color)[ok].mean(),
            flush=True,
        )
    chart.save(out / f"{tag}-surface.png")


if __name__ == "__main__":
    for t in sys.argv[1:]:
        panel(t, {"bimba": -45, "fandisk": -45, "nefertiti": 65}.get(t, 37))
