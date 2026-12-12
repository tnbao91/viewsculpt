"""Orthographic cuts and novel elevated views of the actual exported meshes."""

import numpy as np
import trimesh
from fixtures import photo
from patch46_case import setup
from PIL import Image, ImageDraw, ImageFont
from well47_case import Mesh, dst, model, pics

from viewsculpt.mesh import render, rotation

tags = ["mug", "low", "high", "measured", "slim", "solid"]
size = 640
sheet = Image.new("RGB", (size * 3, 80 + size * 4), "#101923")
font = ImageFont.load_default(size=32)
for i, name in enumerate(["Target", "Audit.46", "Audit.47"]):
    ImageDraw.Draw(sheet).text((size * i + 38, 20), name, font=font)
for i, tag in enumerate(tags):
    t = "high" if tag == "measured" else tag
    cx, cz, a = (
        setup(t)[:3]
        if t == "mug"
        else (-3.37 / 96, 5.14 / 96, -26 if t == "slim" else 68)
    )
    a = np.deg2rad(a)
    u = np.array([np.cos(a), 0, np.sin(a)])
    orig = np.array([cx, 0, cz])
    objects = [
        model(t),
        Mesh.load(dst / f"{tag}-before.glb"),
        Mesh.load(dst / f"{tag}.glb"),
    ]
    frame = Image.new("RGB", (size * 3, size), "#101923")
    draw = ImageDraw.Draw(frame)
    for j, obj in enumerate(objects):
        sec = (
            trimesh.intersections.mesh_plane(
                trimesh.Trimesh(obj.vertices, obj.faces, process=False),
                [-u[2], 0, u[0]],
                orig,
            )
            - orig
        )
        x = size * j + 246 + 428 * (sec @ u)
        y = 320 - 428 * sec[:, :, 1]
        for p in np.stack([x, y], axis=2):
            draw.line(
                p.flatten().tolist(), fill=["#5fe0ca", "#f4a656", "#91c7ff"][j], width=5
            )
    frame.resize((1200, 400), Image.Resampling.LANCZOS).save(dst / f"{tag}-cut.png")
    if i < 4:
        draw.text(
            (20, 8),
            ["MUG", "DEEP", "SHALLOW", "SHALLOW   /   23.6%"][i],
            font=font,
            fill="#aeccdd",
        )
        draw.line((0, 639, 1920, 639), fill="#345566", width=3)
        sheet.paste(frame, (0, 80 + size * i))
    page = Image.new("RGB", (1200, 400 * 7), "#101923")
    for row, elevation in enumerate(range(0, 91, 15)):
        p = np.deg2rad(elevation)
        R = np.array(
            [[1, 0, 0], [0, np.cos(p), -np.sin(p)], [0, np.sin(p), np.cos(p)]]
        ) @ rotation(15 - np.rad2deg(a))
        for j, obj in enumerate(objects):
            img = photo(*render(obj.vertices * 225, obj.faces, R, 400))
            page.paste(img, (400 * j, row * 400), img)
    page.save(dst / f"{tag}.webp", lossless=True)
    if tag == "low":
        inputs = Image.new("RGB", (192 * 5, 192), "#101923")
        for k, v in enumerate(pics(objects[0]).values()):
            inputs.paste(v, (192 * k, 0), v)
        inputs.save(dst / "identical.png")
    print(tag, flush=True)
sheet.resize((960, 1320), Image.Resampling.LANCZOS).save(dst / "sections.png")
