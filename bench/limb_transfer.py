"""Additional poses and an independently specified stool, scored after packaging."""

import sys

import numpy as np
import trimesh
from freeform import Mesh, inputs, reference, review, root, samples, verify
from lod_repair import fix
from scipy import ndimage as nd
from scipy.spatial.transform import Rotation
from skimage.measure import marching_cubes

import viewsculpt

dest = root.parent / "limbs"


def truth(tag, reverse=False):
    if tag in ("clean", "clean-up"):
        return fix(reference("horse-up" if tag == "clean-up" else "horse"))[0]
    if tag in ("horse", "horse-up"):
        return reference(tag)
    if tag in ("yaw", "roll"):
        m = truth("clean-up")
        angles = {"yaw": ("y", 11), "roll": ("z", 90)}[tag]
        return Mesh(
            m.vertices @ Rotation.from_euler(*angles, degrees=True).as_matrix().T,
            m.faces,
        )
    if tag not in ("stool", "rack", "double", "stagger"):
        raise ValueError(tag)
    q = np.linspace(-1, 1, 193, dtype="f")
    x, y, z = np.ogrid[:193, :193, :193]
    x, y, z = q[x], q[y], q[z]
    dx, dy, dz = [
        np.maximum(t, 0) for t in (abs(x) - 0.36, abs(y - 0.47) - 0.07, abs(z) - 0.68)
    ]
    d = np.sqrt(dx * dx + dy * dy + dz * dz) - 0.067
    for i, zc in enumerate(
        [-0.56, -0.29, 0.23, 0.51]
        if tag != "rack"
        else [-0.61, -0.39, -0.14, 0.09, 0.34, 0.58]
    ):
        t = np.clip((0.43 - y) / 1.10, 0, 1)
        right = (i in (0, 3)) if tag == "stagger" else bool(i % 2)
        cx = (1 if right != reverse else -1) * (0.245 + 0.055 * t)
        if tag == "double":
            xdist = abs(x) - abs(cx)
        else:
            xdist = x - cx
        cz = zc * (1 + 0.06 * t)
        arm = np.sqrt(xdist**2 + (z - cz) ** 2 + (y - 0.43 + 1.10 * t) ** 2) - (
            0.081 - 0.024 * t
        )
        np.minimum(d, arm, out=d)
    d = nd.gaussian_filter(d, 1.1)
    v, f, *_ = marching_cubes(
        np.copysign(np.maximum(abs(d), 1e-5), d), 0, allow_degenerate=False
    )
    tm = trimesh.Trimesh(v / 96 - 1, f, process=False)
    if tm.volume < 0:
        tm.invert()
    return Mesh(np.asarray(tm.vertices), np.asarray(tm.faces))


if __name__ == "__main__":
    ver = sys.argv[1]
    assert f"/{ver}/isolate/" in viewsculpt.__file__
    for tag in sys.argv[2:]:
        m = truth(tag)
        print(tag, "reference", verify(m, None), flush=True)
        try:
            vs = list(inputs(m).values())
            res = viewsculpt.reconstruct(vs, aligned=True, size=192, fusion="clay")
            p = res.save(dest / f"{ver}-{tag}.glb")
            obj = Mesh.load(p)
            print(
                tag,
                res.report["comparison"],
                verify(obj, None),
                review(obj, dict(samples(m))),
                flush=True,
            )
        except ValueError as exc:
            print(tag, exc, flush=True)
