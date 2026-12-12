"""Compare target and exported sections in the vertical plane of the handle."""

import numpy as np
import trimesh
from patch46_case import Mesh, dst, model, setup
from PIL import Image, ImageDraw, ImageFont

im = Image.new("RGB", (2100, 1240), "#101923")
draw = ImageDraw.Draw(im)
font = ImageFont.load_default(size=36)
for j, name in enumerate(["Target", "Audit.45", "Audit.46"]):
    draw.text((38 + 700 * j, 18), name, font=font)
for i, tag in enumerate(["mug", "wave"]):
    cx, cz, a, *_ = setup(tag)
    a = np.deg2rad(a)
    u = np.array([np.cos(a), 0, np.sin(a)])
    orig = np.array([cx, 0, cz])
    for j, obj in enumerate(
        [
            model(tag),
            Mesh.load(dst / f"{tag}-before.glb"),
            Mesh.load(dst / f"{tag}.glb"),
        ]
    ):
        sec = (
            trimesh.intersections.mesh_plane(
                trimesh.Trimesh(obj.vertices, obj.faces, process=False),
                [-u[2], 0, u[0]],
                orig,
            )
            - orig
        )
        x = 700 * j + 280 + 465 * (sec @ u)
        y = 361 + 580 * i - 465 * sec[:, :, 1]
        for p in np.stack([x, y], axis=2):
            draw.line(
                p.flatten().tolist(), fill=["#5fe0ca", "#f4a656", "#91c7ff"][j], width=5
            )
        draw.text((700 * j + 535, 580 * i + 95), tag, font=font, fill="#aeccdd")
im.resize((1050, 620), Image.Resampling.LANCZOS).save(dst / "sections.png")
