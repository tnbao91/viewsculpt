"""Compare horizontal front depth traces in registered screen coordinates."""

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from plane_review import Mesh, dest, paths, target


def run():
    image = Image.new("RGB", (1080, 800), "#172130")
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default(size=19)
    small = ImageFont.load_default(size=16)
    colors = ["#e9f1fc", "#ff9876", "#47ead5"]
    for i, title in enumerate(["Target", "Prior", "Final"]):
        x = 40 + 200 * i
        draw.line((x, 32, x + 36, 32), fill=colors[i], width=4)
        draw.text((x + 49, 20), title, font=font, fill="white")
    draw.text(
        (710, 21), "Front depth in pixels   /   192 x 192", font=small, fill="#b6c6d9"
    )
    for j, (tag, cx, cy, width) in enumerate(
        [
            ("radio", 122, 93, 34),
            ("console", 95, 70, 55),
            ("shallow", 78, 90, 45),
            ("deep", 78, 90, 45),
        ]
    ):
        a, b = paths(tag)
        meshes = [target(tag), Mesh.load(a), Mesh.load(b)]
        traces = [
            m.render("front", 192)[0][cy, cx - width : cx + width + 1] for m in meshes
        ]
        left = 54 + 536 * (j % 2)
        top = 115 + 363 * (j // 2)
        draw.text((left, top - 37), f"{tag}    /    y = {cy}", font=font, fill="white")
        lo = np.floor(min(np.min(z[np.isfinite(z)]) for z in traces) / 5) * 5
        hi = np.ceil(max(np.max(z[np.isfinite(z)]) for z in traces) / 5) * 5

        def project(value, top=top, hi=hi, lo=lo):
            return top + 212 * (hi - value) / (hi - lo)

        for val in np.arange(lo, hi + 1, 5):
            y = project(val)
            draw.line((left, y, left + 450, y), fill="#344254")
            draw.text((left - 30, y - 9), str(int(val)), font=small, fill="#b6c6d9")
        for k, z in enumerate(traces):
            draw.line(
                [
                    (left + 450 * i / (len(z) - 1), project(d))
                    for i, d in enumerate(z)
                    if np.isfinite(d)
                ],
                fill=colors[k],
                width=[6, 3, 3][k],
            )
            draw.text(
                (left + k * 154, top + 231),
                f"{z[width]:.2f} px",
                font=font,
                fill=colors[k],
            )
        print(tag, "central z", [round(float(z[width]), 3) for z in traces])
    image.save(dest / "sections.png")


if __name__ == "__main__":
    run()
