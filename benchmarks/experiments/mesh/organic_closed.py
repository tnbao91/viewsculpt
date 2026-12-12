"""Finish the final triangular opening and remove local folds before rendering."""

from body_build import verify
from lod_repair import fix
from organic_data import Mesh, names, np, photo, root, trimesh
from PIL import Image

m = trimesh.load(root / "scan/reference.glb", force="mesh", process=False)
assert m.fill_holes()
r, h = fix(Mesh(np.array(m.vertices), np.array(m.faces)))
case = root / "closed"
case.mkdir(exist_ok=True)
r.save(case / "reference.glb")
m = Mesh.load(case / "reference.glb")
print(h, verify(m, 2))
for k in names:
    im = photo(*m.render(k, 192))
    im.save(case / (k + ".png"))
    a = np.asarray(im)
    b = np.asarray(Image.open(root / "scan" / (k + ".png")))
    print(k, np.any(a != b, axis=2).sum(), (a[:, :, 3] != b[:, :, 3]).sum())
