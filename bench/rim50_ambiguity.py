"""Lengthen only a straight wall. Test for ambiguity under the exact input cameras."""

import numpy as np
from body_build import verify
from fixtures import photo
from PIL import Image
from rim50_cases import names, root

from viewsculpt import Mesh

a = Mesh.load(root / "p8/truth.glb")
q = a.vertices * 96
x, y, z = q.T
floor = (abs(x - 4) < 46) & (abs(y - 0.7) < 36) & (z > 0) & (z < 18.5)
q[floor, 2] -= 8
b = Mesh(q / 96, a.faces)
path = root / "p8/deeper.glb"
b.save(path)
b = Mesh.load(path)
print(verify(b, 2))
im = Image.new("RGB", (960, 384))
for i, k in enumerate([*names, 45]):
    n = 192 if i < 5 else 480
    images = [photo(*m.render(k, n)) for m in [a, b]]
    dif = np.abs(np.array(images[0]).astype(int) - np.array(images[1]))
    print(k, (dif.max(2) > 0).sum(), dif.max(), dif.sum())
    if i < 5:
        im.paste(images[0], (192 * i, 0))
        im.paste(images[1], (192 * i, 192))
    else:
        out = Image.new("RGB", (960, 480))
        for j, img in enumerate(images):
            out.paste(img, (j * 480, 0))
        out.save(root / "release/oblique.png")
im.save(root / "release/paired.png")
