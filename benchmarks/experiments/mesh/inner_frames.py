import sys

import numpy as np
from hidden_review import Mesh, baseline, target
from inner_report import dst
from PIL import Image
from scipy.spatial.transform import Rotation

from viewsculpt.mesh import normals, render, rotation

angles = [(yaw, tilt) for tilt in (-32, -60, 0) for yaw in range(0, 360, 15)]


def build(tag):
    items = [
        target(tag),
        Mesh.load(baseline(tag)),
        Mesh.load(dst / f"{tag}.glb"),
    ]
    size = 300
    N = [normals(m.vertices, m.faces) for m in items]
    for group in range(3):
        sheet = Image.new("RGB", (size * 3, 24 * size))
        for i, (yaw, pitch) in enumerate(angles[group * 24 : (group + 1) * 24]):
            R = Rotation.from_euler("x", pitch, degrees=True).as_matrix() @ rotation(
                yaw
            )
            for j, (m, n) in enumerate(zip(items, N)):
                d, g = render(m.vertices * size * 0.5, m.faces, R, size, n)
                light = 52 + 194 * np.maximum(0, g @ np.array([-0.54, 0.57, 0.61]))
                tile = np.where(
                    np.isfinite(d)[:, :, None],
                    light[:, :, None] * [0.91, 0.97, 1],
                    [17, 25, 35],
                )
                sheet.paste(
                    Image.fromarray(tile.clip(0, 255).astype("uint8")),
                    (size * j, i * size),
                )
        sheet.save(dst / f"{tag}-{group}.webp", lossless=True, method=2)
    print(tag, flush=True)


if __name__ == "__main__":
    for tag in sys.argv[1:]:
        build(tag)
