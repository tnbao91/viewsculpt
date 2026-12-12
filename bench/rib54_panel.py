"""Visual inspection of keys and inset walls under consistent lights."""

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from rib54_run import dst, root, truth

from viewsculpt import Mesh


def meshes(t, trial=False):
    return (
        truth(t),
        Mesh.load(dst / f"{t}-before.glb"),
        Mesh.load(root / f"{t}-final.glb" if trial else dst / f"{t}.glb"),
    )


def panel(tags, out, trial=False):
    n = 320
    im = Image.new("RGB", (3 * n, n * len(tags) + 45), "#0c1723")
    draw = ImageDraw.Draw(im)
    font = ImageFont.load_default(size=21)
    for j, k in enumerate(["Reference", "Audit.53", "Trial" if trial else "Audit.54"]):
        draw.text(
            (j * n + 12, 8), k, font=font, fill=["#54eac9", "#ffb266", "#c29eff"][j]
        )
    for i, (t, angle) in enumerate(tags):
        for j, m in enumerate(meshes(t, trial)):
            z, norm = m.render(angle, n)
            g = 62 + 190 * np.maximum(0, norm @ [-0.57, 0.62, 0.54])
            rgb = np.where(
                np.isfinite(z)[:, :, None],
                g[:, :, None] * [0.92, 0.98, 1],
                [12, 23, 35],
            )
            im.paste(
                Image.fromarray(np.clip(rgb, 0, 255).astype("uint8")),
                (j * n, 45 + n * i),
            )
        draw.text((10, 50 + n * i), t, font=font)
    im.save(out)


if __name__ == "__main__":
    panel([("bin", -48), ("pair", 39), ("blur-locker", 45)], dst / "sample.png")
    panel(
        [("triple", -42), ("rear", 143), ("softbar", -37), ("bevel", 40)],
        dst / "compare.png",
    )
