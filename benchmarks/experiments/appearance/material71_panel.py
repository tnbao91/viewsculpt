import numpy as np
from material71_cases import Mesh, root, tags
from PIL import Image, ImageDraw, ImageFont


def show(objects, mode, out, n=245, angle=28, plain=True):
    im = Image.new("RGB", (n * (4 + int(plain)), len(objects) * n + 36), "#101b28")
    draw = ImageDraw.Draw(im)
    font = ImageFont.load_default(size=17)
    for i, h in enumerate(
        [
            "Input",
            "Reference",
            *(["Plain .70"] if plain else []),
            "Textured .70",
            "Textured .71" if mode == "final" else mode,
        ]
    ):
        draw.text(
            (i * n + 12, 8),
            h,
            font=font,
            fill=["white", "#64ddbf", "#f9b375", "#f9b375", "#bca6ff"][i],
        )
    for j, k in enumerate(objects):
        y = 36 + j * n
        a = root / (k + "-base")
        p = root / (k + "-plain")
        img = Image.open(a / "front.png").resize((n, n))
        im.paste(img, (0, y), img.getchannel("A"))
        draw.text((6, y + 3), k, font=font)
        for i, path in enumerate(
            [
                a / "truth.glb",
                *([p / "standard.glb"] if plain else []),
                a / "standard.glb",
                a / (mode + ".glb"),
            ]
        ):
            m = Mesh.load(path)
            z, g = m.render(angle, n)
            lum = (
                50
                + 172 * np.maximum(g @ [-0.62, 0.45, 0.63], 0)
                + 24 * np.clip(g[:, :, 2], 0, 1)
            )
            rgb = np.where(
                np.isfinite(z[:, :, None]),
                lum[:, :, None] * [0.94, 0.98, 1],
                [16, 27, 40],
            )
            im.paste(
                Image.fromarray(rgb.clip(0, 255).astype("uint8")), ((i + 1) * n, y)
            )
    im.save(root / "release" / out)


if __name__ == "__main__":
    show(
        [
            t[:-5]
            for t in tags[::2]
            if (root / t / "wide.glb").exists()
            and (root / (t[:-5] + "-plain") / "standard.glb").exists()
        ],
        "wide",
        "trial.png",
    )
