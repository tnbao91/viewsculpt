import numpy as np
from edge49_case import Mesh, dst, model
from PIL import Image, ImageDraw, ImageFont
from rim50_cases import root


def meshes(t, trial=False):
    a, b = (
        (model(t), Mesh.load(dst / "console.glb"))
        if t == "console"
        else (Mesh.load(root / t / "truth.glb"), Mesh.load(root / t / "before.glb"))
    )
    c = Mesh.load(root / f"{t}-trial.glb" if trial else root / "release" / f"{t}.glb")
    return a, b, c


def panel(tags, out, trial=False):
    n = 320
    im = Image.new("RGB", (3 * n, n * len(tags) + 45), "#0c1723")
    draw = ImageDraw.Draw(im)
    font = ImageFont.load_default(size=21)
    for j, k in enumerate(["Reference", "Audit.49", "Trial" if trial else "Audit.50"]):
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
    panel([("console", -45), ("console", 65), ("p9", 37)], root / "release/sample.png")
    panel(
        [("p10", -45), ("p11", 65), ("p5", -45), ("p8", 37)],
        root / "release/compare.png",
    )
