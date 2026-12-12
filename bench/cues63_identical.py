"""Two solids with identical orthographic RGB and alpha in all five input views."""

import numpy as np
from cues63_cases import root
from PIL import Image, ImageDraw, ImageFont

from viewsculpt.images import ROT


def layout(sign):
    # World positions in pixels. The support radii are smaller than the gaps.
    return np.array([[-44, 18], [-18, -44], [18, 44], [44, -18]]) * [1, sign]


def render(sign, angle):
    u, v = np.meshgrid(np.arange(192) - 95.5, 95.5 - np.arange(192))
    if angle == "top":
        depth = np.where(u * u + v * v <= 68**2, 66.0, -np.inf)
        normal = np.stack([0 * u, 0 * u, np.ones_like(u)], -1)
    else:
        if angle in ROT:
            r = ROT[angle][[0, 2]][:, [0, 2]]
        else:
            a = np.deg2rad(angle)
            r = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
        depth = np.full_like(u, -np.inf)
        normal = np.zeros((*u.shape, 3))
        for x, z, rad, low, high in [(0, 0, 68, 50, 66)] + [
            (x, z, 7, -66, 50) for x, z in layout(sign) @ r.T
        ]:
            dx = u - x
            dz = np.sqrt(np.maximum(rad**2 - dx**2, 0))
            hit = (v > low) & (v < high) & (abs(dx) < rad) & (z + dz > depth)
            depth[hit] = (z + dz)[hit]
            normal[hit] = np.stack([dx / rad, dx * 0, dz / rad], -1)[hit]
    g = 60 + 172 * np.clip(normal @ [-0.48, 0.54, 0.68], 0, 1)
    rgb = np.where(
        np.isfinite(depth)[:, :, None], g[:, :, None] * [0.87, 0.98, 1], [16, 27, 40]
    ).astype("uint8")
    return rgb, depth


angles = ["front", "left", "back", "right", "top", 37]
out = Image.new("RGB", (6 * 192, 460), "#101b28")
d = ImageDraw.Draw(out)
for i, k in enumerate(angles):
    (a, x), (b, y) = [render(s, k) for s in (1, -1)]
    shared = np.isfinite(x) & np.isfinite(y)
    count = np.any(a != b, 2).sum()
    print(k, count, np.mean(abs(x[shared] - y[shared])))
    if isinstance(k, str):
        assert count == 0 and np.array_equal(np.isfinite(x), np.isfinite(y))
    else:
        assert count > 2000
    for j, m in enumerate([a, b]):
        out.paste(Image.fromarray(m), (i * 192, 32 + j * 192))
        if i == 0:
            d.text((5, 32 + j * 192), "AB"[j], font=ImageFont.load_default(size=17))
    d.text(
        (i * 192 + 10, 6),
        str(k) if i < 5 else "Extra view 37°",
        font=ImageFont.load_default(size=16),
    )
    d.text(
        (i * 192 + 10, 425),
        f"{count} RGB differences",
        fill="#68dfbc" if i < 5 else "#ffaf7f",
        font=ImageFont.load_default(size=15),
    )
out.save(root / "release/identical.png")
