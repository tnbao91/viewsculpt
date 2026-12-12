"""Three watertight reference meshes with byte-identical 5-view inputs."""

import numpy as np
from arch_cases import folder
from arch_fixture import model, pics
from body_probe import grid
from freeform import Mesh, verify
from PIL import Image, ImageDraw, ImageFont

from audit import plot
from viewsculpt.metrics import score


def check():
    ref = model("round")
    images = pics(ref)
    x, y, z = ref.vertices.T
    t = np.clip((-0.12 - y) / 0.34, 0, 1)
    offsets = np.column_stack([0.394 + 0.036 * t - abs(x), 0.226 + 0.019 * t - abs(z)])
    # Only move the part of a leg occluded by its neighbours on both axes.
    w = (
        np.clip((offsets.min(1) - 0.054) / 0.040, 0, 1)
        * np.clip((-y - 0.353) / 0.045, 0, 1)
        * np.clip((y + 0.462) / 0.046, 0, 1)
    )
    models = {"Round": ref}
    for label, amount in [("Indented", 0.032), ("Squared", -0.012)]:
        v = ref.vertices.copy()
        v[:, [0, 2]] += np.sign(v[:, [0, 2]]) * w[:, None] * amount
        m = Mesh(v, ref.faces)
        diff = [
            np.count_nonzero(np.asarray(p) != np.asarray(images[k]))
            for k, p in pics(m).items()
        ]
        print(label, diff, verify(m, None), flush=True)
        assert not any(diff)
        models[label] = m
    models["audit.21"] = Mesh.load(folder / "arches-round.glb")
    plot("arches/release/hidden.png", models, ["bottom", 37, 65], True)
    sections = [grid(m, 192, 0, 192)[135] for m in models.values()]
    chart = Image.new("RGB", (1024, 296), "#182029")
    draw = ImageDraw.Draw(chart)
    for i, (name, section) in enumerate(zip(models, sections, strict=True)):
        rgb = np.full((192, 192, 3), [24, 32, 41], dtype=np.uint8)
        rgb[section] = [198, 208, 220]
        rgb[section & ~sections[0]] = [55, 212, 226]
        rgb[~section & sections[0]] = [255, 92, 100]
        chart.paste(
            Image.fromarray(rgb).crop((99, 117, 139, 157)).resize((256, 256), 0),
            (i * 256, 40),
        )
        draw.text(
            (i * 256 + 12, 12), name, fill="white", font=ImageFont.load_default(size=18)
        )
        print(
            name,
            "xor",
            np.sum(section ^ sections[0]),
            "against GLB",
            np.sum(section ^ sections[-1]),
        )
    chart.save(folder / "release/hidden-cut.png")
    for name, m in list(models.items())[:-1]:
        a = m.render("bottom", 192)
        b = models["audit.21"].render("bottom", 192)
        d = np.abs(
            a[0][np.isfinite(a[0]) & np.isfinite(b[0])]
            - b[0][np.isfinite(a[0]) & np.isfinite(b[0])]
        )
        print(name, score(a, b)["depth_mae"], np.percentile(d, 99), d.max())


if __name__ == "__main__":
    check()
