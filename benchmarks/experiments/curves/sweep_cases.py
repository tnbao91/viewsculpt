"""Stress tests for occluding, independently connected limbs."""

import sys

import numpy as np
from occ_cross import Mesh, crossed, gaussian_filter, marching_cubes, root
from scipy.spatial.transform import Rotation
from sweep_probe import inputs

out = root.parent / "sweep/release"
out.mkdir(exist_ok=True)
tags = ["cross", "turn", "side", "fork", "trio"]


def truth(tag):
    if tag == "original":
        return crossed()
    if tag in ["cross", "turn", "side"]:
        m = crossed()
        yaw = {"cross": 0, "turn": 32, "side": 90}[tag]
        return Mesh(
            m.vertices @ Rotation.from_euler("y", yaw, degrees=True).as_matrix().T,
            m.faces,
        )
    p = np.linspace(-1, 1, 193, dtype="f")
    x, y, z = p[:, None, None], p[None, :, None], p[None, None, :]
    a = np.sqrt((x / 0.67) ** 2 + ((y + 0.58) / 0.28) ** 2 + (z / 0.6) ** 2) - 1
    if tag == "fork":
        arms = [
            (-0.37, 0.15, 0.47, 0.26, 0.58, 0.13),
            (0.25, -0.21, -0.4, -0.4, 0.69, 0.17),
        ]
    elif tag == "trio":
        arms = [
            (-0.36, 0.25, 0.45, 0.31, 0.68, 0.12),
            (0.38, -0.18, -0.46, -0.29, 0.51, 0.14),
            (-0.28, -0.33, 0.08, -0.55, 0.74, 0.105),
        ]
    else:
        raise ValueError(tag)
    for sx, sz, ex, ez, ey, r in arms:
        vec = np.array([ex - sx, ey + 0.54, ez - sz])
        t = np.clip(
            ((x - sx) * vec[0] + (y + 0.54) * vec[1] + (z - sz) * vec[2])
            / np.dot(vec, vec),
            0,
            1,
        )
        limb = (
            np.sqrt(
                (x - sx - t * vec[0]) ** 2
                + (y + 0.54 - t * vec[1]) ** 2
                + (z - sz - t * vec[2]) ** 2
            )
            / (r * (1 - 0.15 * t))
            - 1
        )
        a = np.minimum(a, limb)
    v, f, *_ = marching_cubes(gaussian_filter(a, 1.5), 0, allow_degenerate=False)
    v = v / 96 - 1
    i, j, k = v[f.T]
    if (i * np.cross(j, k)).sum() < 0:
        f = f[:, ::-1].copy()
    # Relax collapsed marching-cubes slivers before rendering any inputs.
    import trimesh

    t = trimesh.Trimesh(v, f, process=False)
    for i in np.unique(f[t.area_faces < 1e-12]):
        v[i] = 0.9 * v[i] + 0.1 * v[t.vertex_neighbors[i]].mean(axis=0)
    return Mesh(v, f)


if __name__ == "__main__":
    from body_build import verify
    from research_geometry import reconstruct

    import viewsculpt

    ver = sys.argv[1]
    assert f"/{ver}/isolate/" in viewsculpt.__file__
    for tag in sys.argv[2:]:
        ref = truth(tag)
        print(tag, verify(ref, None), flush=True)
        vs = inputs(ref)
        try:
            res = reconstruct(list(vs.values()), size=192, aligned=True, fusion="clay")
            print(
                res.save(out / f"{ver}-{tag}.glb"), res.report["comparison"], flush=True
            )
        except ValueError as e:
            print(tag, e, flush=True)
