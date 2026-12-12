"""Two closed surfaces produce identical five-view matte photographs."""

import numpy as np
import trimesh
from meridian_cases import Mesh, out, pics, verify
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial.transform import Rotation

from viewsculpt.mesh import render, rotation


def make(h):
    line = np.array(
        [
            (0, -0.36),
            (0.61, -0.36),
            (0.61, 0.36),
            (0.46, 0.36),
            (0.46, 0.32),
            (0.46, h + 0.04),
            (0.46, h),
            (0.42, h),
            (0, h),
        ]
    )
    tm = trimesh.creation.revolve(line, sections=144)
    v = tm.vertices[:, [0, 2, 1]].copy()
    v[:, 2] *= -1
    return Mesh(v, tm.faces.copy())


objects = [make(h) for h in (0.10, -0.22)]
for i, m in enumerate(objects):
    print(verify(m, None))
    m.save(out / f"pair-{i}.glb")
photos = [pics(m) for m in objects]
for key, a in photos[0].items():
    x, y = np.asarray(a), np.asarray(photos[1][key])
    print(key, np.count_nonzero(np.any(x != y, axis=2)))
    np.testing.assert_array_equal(x, y)
page = Image.new("RGB", (920, 538), "#101923")
dr = ImageDraw.Draw(page)
font = ImageFont.load_default(size=17)
for col, name in enumerate(
    ["Front input", "Top input", "New view  /  42 degrees", "Center section"]
):
    dr.text((col * 224 + 15, 16), name, font=font, fill="white")
for i, m in enumerate(objects):
    R = Rotation.from_euler("x", 42, degrees=True).as_matrix() @ rotation(0)
    for col, view in enumerate(
        [
            photos[i]["front"],
            photos[i]["top"],
            __import__("fixtures").photo(*render(m.vertices * 96, m.faces, R, 192)),
        ]
    ):
        page.paste(view, (col * 224 + 15, i * 238 + 48), view)
    dr.text(
        (685, i * 238 + 55),
        ["A   /   24.96 px", "B   /   55.68 px"][i],
        font=font,
        fill="#74e1cf",
    )
    d = m.render("top", 192)[0][96]
    dr.line(
        [(700 + k, i * 238 + 175 - 2 * z) for k, z in enumerate(d) if np.isfinite(z)],
        fill="#74e1cf",
        width=3,
    )
    dr.line(
        [
            (736, i * 238 + 106),
            (736, i * 238 + 244),
            (854, i * 238 + 244),
            (854, i * 238 + 106),
        ],
        fill="#6e91a9",
        width=2,
    )
page.save(out / "ambiguity.png")
