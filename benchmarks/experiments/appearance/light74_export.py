import numpy as np
import trimesh
from light74_metrics import Mesh, dst, root, tags
from oblique_audit import angles
from planes73_cases import flat
from planes73_metrics import save
from transfer_review import yaws

from viewsculpt.mesh import normals, render, rotation
from viewsculpt.metrics import score


def projections(v, f, n):
    for yaw, pitch in angles + [(y, 0) for y in yaws]:
        p = np.deg2rad(pitch)
        tilt = np.array(
            [[1, 0, 0], [0, np.cos(p), -np.sin(p)], [0, np.sin(p), np.cos(p)]]
        )
        yield render(v * 96, f, tilt @ rotation(yaw), 192, n)


rows = []
for t in tags:
    p = root / t
    m = Mesh.load(p / "revised.glb")
    m.save(p / "flat.glb", flat=True)
    truth = flat(Mesh.load(p / "truth.glb"))
    refs = list(
        projections(truth.vertices, truth.faces, normals(truth.vertices, truth.faces))
    )
    row = dict(tag=t)
    for mode in ["standard", "revised", "flat"]:
        q = p / (mode + ".glb")
        o = next(iter(trimesh.load_scene(q, process=False).geometry.values()))
        assert "vertex_normals" in o._cache.cache
        if mode == "flat":
            assert np.array_equal(o.triangles, m.vertices[m.faces])
        row[mode] = np.mean(
            [
                score(a, b)["normal_deg"]
                for a, b in zip(
                    refs,
                    projections(
                        np.array(o.vertices),
                        np.array(o.faces),
                        np.array(o.vertex_normals),
                    ),
                )
            ]
        )
        row[mode + "_bytes"] = q.stat().st_size
    rows.append(row)
    print(row, flush=True)
save(dst / "shading.csv", rows)
print({k: np.mean([r[k] for r in rows]) for k in rows[0] if k != "tag"})
