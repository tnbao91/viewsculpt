import json

import numpy as np
from match76 import Mesh, c, root
from PIL import Image, ImageDraw, ImageFont

from viewsculpt.mesh import raster, rotation
from viewsculpt.multiview import topology
from viewsculpt.surface import conflicts

dst = root / "release"
n = 256


def panel(heads, rows):
    img = Image.new("RGB", (n * len(heads), n * rows + 36), "#101b28")
    draw = ImageDraw.Draw(img)
    for i, h in enumerate(heads):
        draw.text(
            (i * n + 12, 6), h, font=ImageFont.load_default(size=18), fill="#7ddfd4"
        )
    return img


def view(m, yaw, col):
    R = rotation(yaw)
    a = np.deg2rad(30)
    R = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]]) @ R
    v = m.vertices * 0.91
    if col:
        z, g = raster(v @ R.T * n, m.faces, m.colors[:, :3].astype(float), n * 2)
    else:
        z, g = Mesh(v @ R.T, m.faces).render(0, n * 2)
        g = (58 + 160 * np.maximum(g @ [-0.54, 0.5, 0.64], 0))[..., None] * [
            0.91,
            0.97,
            1,
        ]
    return Image.fromarray(
        np.where(np.isfinite(z[..., None]), g, [16, 27, 40])
        .clip(0, 255)
        .astype("uint8")
    ).resize((n, n), Image.Resampling.LANCZOS)


img = panel(["Shift - default", "Option A", "Option B"], 2)
q = root / "Shift"
for i, p in enumerate([q / "revised.glb", *sorted((q / "choices").glob("*.glb"))]):
    m = Mesh.load(p)
    assert topology(m.vertices, m.faces) == (1, 0) and not len(
        conflicts(m.vertices, m.faces)[0]
    )
    for j, yaw in enumerate([37, -38]):
        img.paste(view(m, yaw, False), (i * n, j * n + 36))
    print(
        p.name,
        [
            np.count_nonzero(
                np.isfinite(m.render(k, 192)[0])
                ^ (np.array(Image.open(q / (k + ".png")))[:, :, 3] > 0)
            )
            for k in c.names
        ],
    )
assert i == 2
img.save(dst / "options.png")
img = panel(["Input - front", "Input - top", "Unlit GLB +37", "Unlit GLB -38"], 3)
stats = {}
for j, t in enumerate(["Mixed", "Stack", "Quad"]):
    q = root / t
    m = Mesh.load(q / "color.glb")
    assert json.loads((q / "color.json").read_text())["sections"]["palette"]
    stats[t] = {}
    for k in c.names:
        a = np.array(Image.open(q / (k + ".png")))
        z, g = raster(
            m.vertices @ rotation(k).T * 96, m.faces, m.colors[:, :3].astype(float), 192
        )
        mask = a[:, :, 3] > 0
        assert np.array_equal(mask, np.isfinite(z))
        stats[t][k] = np.mean(abs(a[mask, :3].astype(float) - g[mask]))
    for i, k in enumerate(["front", "top"]):
        a = Image.open(q / (k + ".png")).resize((n, n))
        img.paste(a, (n * i, j * n + 36), a.getchannel("A"))
    for i, yaw in enumerate([37, -38]):
        img.paste(view(m, yaw, True), ((i + 2) * n, j * n + 36))
img.save(dst / "color.png")
print(stats)
(dst / "color-errors.json").write_text(json.dumps(stats, indent=2))
