"""Sensitivity to wall thickness in a tapered open vessel. No selector changes."""

import general57_score as score
import numpy as np
import trimesh
from PIL import Image, ImageDraw, ImageFont
from radial66_hold import images, root

from viewsculpt import Mesh, prepare
from viewsculpt.clay import measure
from viewsculpt.revolution import profile

score.root = root
vs = prepare(images("cup"), 192, aligned=True)
r = profile(vs)[1]
idx = np.flatnonzero(r)
y = 95.5 - idx
slope, offset = np.polyfit(y, r[idx], 1)
bottom, top = y.min() - 0.5, y.max() + 0.5
p = root / "cup"
for w in [2, 4, 6, 8]:
    # Assume a constant horizontal thickness; equal floor and wall thickness.
    path = [
        (0, bottom),
        (bottom * slope + offset, bottom),
        (top * slope + offset, top),
        (top * slope + offset - w, top),
        ((bottom + w) * slope + offset - w, bottom + w),
        (0, bottom + w),
    ]
    obj = trimesh.creation.revolve(np.array(path), sections=128)
    x, h, z = obj.vertices.T
    m = Mesh(np.c_[x, z, -h] / 96, obj.faces)
    mode = "wall" + str(w)
    m.save(p / (mode + ".glb"))
    score.audit("cup", mode)

im = Image.new("RGB", (1000, 458), "#101b28")
d = ImageDraw.Draw(im)
font = ImageFont.load_default(size=16)
for i, (name, txt) in enumerate(
    [
        ("truth", "Reference"),
        ("final", "Selected .66"),
        ("wall2", "Trial 2 px"),
        ("wall4", "Trial 4 px"),
        ("wall8", "Trial 8 px"),
    ]
):
    m = Mesh.load(p / (name + ".glb"))
    obj = trimesh.Trimesh(m.vertices, m.faces, process=False)
    section = obj.section([0, 0, 1], [0, 0, 0])
    x = 100 + 200 * i
    for curve in section.discrete:
        points = [(x + a * 210, 219 - b * 210) for a, b, c in curve]
        d.polygon(
            points, fill=["#66dec0", "#ffa879", "#adacff", "#adacff", "#adacff"][i]
        )
    z = m.render("top", 192)[0]
    h = np.median(z[94:98, 94:98])
    depth = np.max(z) - h
    d.text((x, 22), txt, anchor="mm", font=font)
    d.text((x, 414), f"Depth {depth:.1f} px", anchor="mm", font=font)
    print(name, depth)
im.save(root / "release/cavity.png")

# Fit on input views only. Do not use truth scores for ranking.
loss = {
    k: measure(Mesh.load(p / (k + ".glb")), vs[-1:])
    for k in ["final", "wall2", "wall4", "wall6", "wall8"]
}
print("top image residual", loss, "selected", min(loss, key=loss.get))
