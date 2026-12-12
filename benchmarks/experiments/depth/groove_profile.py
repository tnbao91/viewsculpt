"""Cut the central front slot through the ground truth and the saved meshes."""

import numpy as np
import trimesh
from crease_cases import fixture
from groove_review import Mesh, folder, root
from PIL import Image, ImageDraw, ImageFont

if __name__ == "__main__":
    models = [
        ("Reference", fixture("steps")),
        ("audit.18", Mesh.load(root / "crease-steps.glb")),
        ("audit.19", Mesh.load(root / "relief19-steps.glb")),
    ]
    chart = Image.new("RGB", (1080, 462), "#182029")
    draw = ImageDraw.Draw(chart)
    font = ImageFont.load_default(size=18)
    for i, (label, m) in enumerate(models):
        x = i * 360 + 25
        draw.text((x, 10), label, font=font, fill="white")
        obj = trimesh.Trimesh(m.vertices, m.faces, process=False)
        lines = trimesh.intersections.mesh_plane(
            obj, np.array([1.0, 0, 0]), np.array([0.11, 0, 0])
        )
        for j in range(16):
            draw.line((x + j * 20, 55, x + j * 20, 406), fill="#30404f")
        for j in range(18):
            draw.line((x, 55 + j * 20, x + 300, 55 + j * 20), fill="#30404f")
        for line in lines:
            path = [
                (x + 15 + 960 * (z - 0.21), 225 - 960 * (y + 0.51)) for _, y, z in line
            ]
            if all(55 <= b <= 406 and x <= a <= x + 300 for a, b in path):
                draw.line(path, fill="#f4ba5f" if i else "#75ded8", width=3)
        draw.text((x, 422), "Grid spacing  2 px", font=font, fill="#cad6dd")
    chart.save(folder / "steps-slot.png")
