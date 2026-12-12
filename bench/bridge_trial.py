import numpy as np
import trimesh
from freeform import Mesh, inputs, plot, reference, review, root, samples, verify
from islands import field
from scipy import ndimage as nd
from skimage.measure import marching_cubes

from viewsculpt import clay
from viewsculpt.refine import refine
from viewsculpt.surface import guard
from viewsculpt.volume import lifted


def restore(a, hull):
    solid = a > 0
    labels, n = nd.label(solid)
    counts = np.bincount(labels.ravel())[1:]
    if n != 2:
        raise ValueError("need two components")
    idx = counts.argmin() + 1
    reach = nd.binary_dilation(labels == idx, iterations=len(a) // 6)
    votes = np.zeros_like(a, dtype=np.uint8)
    for j in range(3):
        missing = hull.any(j) & ~solid.any(j)
        blobs, k = nd.label(missing)
        area = np.bincount(blobs.ravel())
        use = missing & (area[blobs] > len(a) * 0.1)
        votes += np.expand_dims(nd.binary_dilation(use, iterations=3), j)
    mask = reach & hull & (votes >= 2)
    add = nd.gaussian_filter(
        np.clip(
            nd.distance_transform_edt(mask) - nd.distance_transform_edt(~mask), -3, 3
        ),
        0.95,
    )
    gain = np.maximum(0, add - a)
    b = a + nd.gaussian_filter(gain, 0.65)
    print("added", np.sum((b > 0) & ~solid), "components", nd.label(b > 0)[1])
    return b


if __name__ == "__main__":
    ref = reference("horse-up")
    vs = list(inputs(ref).values())
    a = field(vs)
    hull = np.ones_like(a, bool)
    for view in vs:
        hull &= lifted(view.mask, view.R)
    b = restore(a, hull)
    v, f, *_ = marching_cubes(
        np.copysign(np.maximum(abs(b), 0.002), b), 0, allow_degenerate=False
    )
    tm = trimesh.Trimesh(v.astype(float) - 95.5, f, process=False)
    if tm.volume < 0:
        tm.invert()
    print(tm.body_count, tm.euler_number, flush=True)
    v, f = np.asarray(tm.vertices), np.asarray(tm.faces)
    q, _ = refine(v, f, vs, 4, 1.0)
    q, _ = guard(v / 96, q / 96, f)
    m = Mesh(q, f)
    q, info = clay.select(m, vs)
    obj = Mesh(q, f)
    obj, r = clay.relight(obj, vs, clay.measure(obj, vs))
    print(
        info["selected"],
        info["initial_iou"],
        clay.measure(obj, vs),
        review(obj, dict(samples(ref))),
        verify(obj, None),
        flush=True,
    )
    obj.save(root / "bridge-horse-up.glb")
    plot(
        "freeform/bridge-horse-up.png",
        {"Reference": ref, "bridge": obj},
        ["front", 37, 125, -45],
        True,
    )
