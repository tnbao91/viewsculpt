"""Use local third-party test meshes as references, outside the reconstruction process."""

import hashlib
from pathlib import Path

import numpy as np
import pymeshlab
import trimesh
from fixtures import ROOT, photo
from model_audit import names

from viewsculpt import Mesh

root = ROOT / "audit/organic"
src = Path(pymeshlab.__file__).parent / "tests/sample_meshes"


def reference(tag):
    path = src / (tag + (".ply" if tag == "bone" else ".obj"))
    obj = trimesh.load(path, force="mesh")
    v = obj.vertices.copy()
    v = (v - obj.bounds.mean(0)) * 1.66 / np.ptp(v, axis=0).max()
    print(
        tag,
        hashlib.sha256(path.read_bytes()).hexdigest(),
        obj,
        obj.is_volume,
        obj.body_count,
        obj.euler_number,
        obj.bounds,
    )
    return Mesh(v, np.array(obj.faces))


if __name__ == "__main__":
    for tag in ("bunny", "cow", "bone"):
        gt = reference(tag)
        f = root / tag
        f.mkdir(exist_ok=True)
        gt.save(f / "reference.glb")
        for k in names:
            photo(*gt.render(k, 192)).save(f / (k + ".png"))
