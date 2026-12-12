"""Compare the cabinet before and after correction using the same surface samples."""

import numpy as np
from band_unseen import Mesh, distances, dst, model, probes
from inner_normals import interpolate
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial.transform import Rotation

from viewsculpt.mesh import render, rotation

obj = model("cabinet")
meshes = [obj, Mesh.load(dst / "cabinet-input.glb"), Mesh.load(dst / "cabinet.glb")]
p, s = probes(obj, 72451, 120000)
p = p[~s]
N = interpolate(obj, p)
d, e = [], []
for b in meshes[1:]:
    d.append(distances(b, p))
    e.append(np.degrees(np.arccos(np.clip((N * interpolate(b, p)).sum(1), -1, 1))))
for key, (x, y), threshold in [("distance", d, 1), ("angle", e, 30)]:
    print(
        key,
        "mean",
        x.mean(),
        y.mean(),
        "above threshold",
        sum(x > threshold),
        sum(y > threshold),
        "persistent",
        sum((x > threshold) & (y > threshold)),
        "introduced",
        sum((x <= threshold) & (y > threshold)),
    )
page = Image.new("RGB", (1140, 670), "#111923")
dr = ImageDraw.Draw(page)
for col, (mesh, title) in enumerate(
    zip(meshes, ["Target", "Before inner correction", "Audit.33"], strict=True)
):
    dr.text(
        (col * 380 + 10, 10), title, fill="white", font=ImageFont.load_default(size=20)
    )
    for row, yaw in enumerate([35, -55]):
        R = Rotation.from_euler("x", -35, degrees=True).as_matrix() @ rotation(yaw)
        depth, n = render(mesh.vertices * 300, mesh.faces, R, 600)
        light = 60 + 190 * np.maximum(0, n @ np.array([-0.48, 0.53, 0.699]))
        rgb = np.where(
            np.isfinite(depth)[:, :, None],
            light[:, :, None] * [0.93, 0.97, 1],
            [17, 25, 35],
        )
        page.paste(
            Image.fromarray(rgb.clip(0, 255).astype("uint8")).crop(
                (110, 246, 490, 556)
            ),
            (380 * col, 38 + row * 312),
        )
page.save(dst / "cabinet-detail.png")
