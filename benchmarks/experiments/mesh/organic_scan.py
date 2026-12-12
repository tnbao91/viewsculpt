"""Prepare a separate Stanford Bunny reference with holes filled for depth rendering."""

import numpy as np
import pymeshlab as pm
import trimesh
from organic_data import Mesh, names, photo, root

s = pm.MeshSet()
s.load_new_mesh(str(root / "scan.ply"))
s.meshing_remove_unreferenced_vertices()
m = s.current_mesh()
n = m.face_number()
print("before", m.vertex_number(), n)
print(s.meshing_close_holes(maxholesize=1000, refinehole=False))
m = s.current_mesh()
v = m.vertex_matrix()
f = m.face_matrix()
tm = trimesh.Trimesh(v, f, process=False)
print(
    "after",
    tm,
    tm.is_volume,
    tm.euler_number,
    "area added",
    tm.area_faces[n:].sum() / tm.area,
)
v = (v - tm.bounds.mean(0)) * 1.66 / np.ptp(v, axis=0).max()
gt = Mesh(v, f)
folder = root / "scan"
folder.mkdir(exist_ok=True)
gt.save(folder / "reference.glb")
for k in names:
    photo(*gt.render(k, 192)).save(folder / (k + ".png"))
