import csv

import numpy as np
import trimesh
from PIL import Image, ImageDraw, ImageFont
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from sweep79_blind import fresh
from sweep79_score import Mesh, angles, dst, order, root

from viewsculpt.mesh import rotation

tags = order + list(fresh)
angles.update({k: v[-1] for k, v in fresh.items()})


def meshes(t):
    return [Mesh.load(root / t / "truth.glb")] + [
        Mesh.load(root / t / (k + ".glb")) for k in ("final", "ship")
    ]


def draw(m, yaw, pitch, scale, center):
    theta = np.deg2rad(pitch)
    R = np.array(
        [
            [1, 0, 0],
            [0, np.cos(theta), -np.sin(theta)],
            [0, np.sin(theta), np.cos(theta)],
        ]
    ) @ rotation(yaw)
    z, N = Mesh((m.vertices - center) @ R.T * scale, m.faces).render(0, 640)
    value = (
        56
        + 165 * np.maximum(0, N @ [-0.45, 0.54, 0.71])
        + 25 * np.maximum(0, N[:, :, 2])
    )
    return Image.fromarray(
        np.where(
            np.isfinite(z[:, :, None]),
            value[:, :, None] * [0.92, 0.97, 1],
            [15, 25, 37],
        )
        .clip(0, 255)
        .astype("uint8")
    ).resize((320, 320), Image.Resampling.LANCZOS)


def panel(items, name):
    img = Image.new("RGB", (960, 320 * len(items) + 38), "#0f1925")
    d = ImageDraw.Draw(img)
    for i, k in enumerate(["Reference", "Audit 79.1", "Audit 79.3"]):
        d.text(
            (i * 320 + 12, 5),
            k,
            font=ImageFont.load_default(size=20),
            fill=["#9bdbff", "#ffc873", "#6ff8c7"][i],
        )
    for j, (t, *args) in enumerate(items):
        for i, m in enumerate(meshes(t)):
            img.paste(draw(m, *args), (320 * i, 320 * j + 38))
        if name:
            d.text(
                (10, 320 * j + 40),
                t.removesuffix("-base"),
                font=ImageFont.load_default(size=16),
                fill="#9bdbff",
            )
    img.save(dst / name)


cases = [*fresh, "Tilted", "Screen"]
panel([(t, -angles[t] + 59, 18, 0.90, 0) for t in cases], "paired.png")


def centers(m):
    obj = trimesh.Trimesh(m.vertices * 96, m.faces, process=False)
    section = obj.section([0, 1, 0], [0, -52.25, 0])
    return np.array([((v.max(0) + v.min(0)) / 2)[[0, 2]] for v in section.discrete])


with (dst / "pairs.csv").open("w") as fp:
    writer = csv.writer(fp)
    writer.writerow(
        ["tag", "reference", "audit79.1", "audit79.3", "max_center_error_px"]
    )
    for t in cases:
        a, b, c = [centers(m) for m in meshes(t)]
        cost = cdist(a, c)
        err = cost[linear_sum_assignment(cost)].max()
        print(t, len(a), len(b), len(c), err)
        writer.writerow([t, len(a), len(b), len(c), err])
