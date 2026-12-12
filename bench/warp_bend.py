import numpy as np

from viewsculpt.mesh import normals


def energy(m):
    v = m.vertices * 96
    f = m.faces
    n = normals(v, f)
    a, b, c = v[f.T]
    area = np.linalg.norm(np.cross(b - a, c - a), axis=1)
    i, j = f.ravel(), np.roll(f, 1, axis=1).ravel()
    k = np.linalg.norm(n[i] - n[j], axis=1) / np.maximum(
        0.15, np.linalg.norm(v[i] - v[j], axis=1)
    )
    flat = np.max(abs(n), 1) > 0.999
    return np.average(
        np.c_[k, np.minimum(k, 0.3), np.minimum(k, 0.12), flat[i]],
        axis=0,
        weights=area.repeat(3),
    )


if __name__ == "__main__":
    from model_audit import DIR
    from warp_batch import cases, out, source
    from warp_build import read

    from viewsculpt import Mesh

    for case in [*cases, "loop", "bowl", "pot", "panel", "seal"]:
        if case in cases:
            path = source(case)[-1]
            folder = out / case
        else:
            path = DIR.parent / "transfer" / (case + "-edge.glb")
            folder = out.parent / "objects" / case / "warp"
        e = energy(Mesh.load(path))
        chosen = read(folder / "decision.json")["selected"]
        print(case, e.round(4), (energy(Mesh.load(folder / chosen)) / e).round(3))
