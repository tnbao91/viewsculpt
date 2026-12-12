"""Measure distance to reconstructed triangles on fixed area-weighted reference probes."""

import sys

import igl
import numpy as np
import trimesh
from freeform import Mesh, reference
from hermite_cases import fixture, out
from transfer_review import names

from viewsculpt.mesh import rotation

root = out.parent / "hidden"


def visible(m, pts):
    tree = igl.AABB()
    # Keep small triangles above the intersection tolerance in pixel space.
    v = m.vertices * 96
    pts = pts * 96
    tree.init(v, m.faces)
    seen = np.zeros(len(pts), bool)
    for name in names:
        idx = np.flatnonzero(~seen)
        if not len(idx):
            break
        direction = np.tile(rotation(name)[2], (len(idx), 1)).astype(float)
        hits = tree.intersect_ray_first(
            v, m.faces, pts[idx] + direction * 1e-6, direction
        )[0]
        seen[idx[hits < 0]] = True
    return seen


def probes(m, seed=1729, count=50000):
    mesh = trimesh.Trimesh(m.vertices, m.faces, process=False)
    p, _ = trimesh.sample.sample_surface(mesh, count, seed=seed)
    return p, visible(m, p)


def distances(m, p):
    d = igl.point_mesh_squared_distance(p, m.vertices, m.faces)[0]
    return np.sqrt(np.maximum(d, 0)) * 96


def truth(tag):
    if tag in ("round", "tortoise", "beam"):
        from arch_fixture import model

        return model(tag)
    return fixture(tag) if tag in ("pig", "flat", "lean") else reference(tag)


if __name__ == "__main__":
    for tag in sys.argv[1:]:
        p, s = probes(truth(tag))
        np.savez(root / f"{tag}.npz", p=p, s=s)
        for step in [0, 8, -28]:
            if not (root / f"{tag}-{step}.glb").exists():
                continue
            m = Mesh.load(root / f"{tag}-{step}.glb")
            d = distances(m, p)
            print(
                tag,
                step,
                round(1 - s.mean(), 4),
                np.round([d[s].mean(), d[~s].mean(), np.percentile(d[~s], 95)], 4),
                flush=True,
            )
