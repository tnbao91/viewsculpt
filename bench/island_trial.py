from freeform import (
    Mesh,
    inputs,
    np,
    plot,
    reference,
    review,
    root,
    samples,
    sys,
    trimesh,
    verify,
)
from islands import field, marching_cubes, nd

from viewsculpt import clay
from viewsculpt.refine import refine
from viewsculpt.surface import guard

tag = sys.argv[1]
ref = reference(tag)
vs = list(inputs(ref).values())
refs = dict(samples(ref))
a = field(vs)
models = {"Reference": ref}
for k in sys.argv[2:]:
    b = nd.gaussian_filter(a, float(k))
    v, f, *_ = marching_cubes(
        np.copysign(np.maximum(abs(b), 0.002), b), 0, allow_degenerate=False
    )
    tm = trimesh.Trimesh(v.astype(float) - 95.5, f, process=False)
    tm = max(tm.split(only_watertight=False), key=lambda t: len(t.faces))
    if tm.volume < 0:
        tm.invert()
    v, f = np.asarray(tm.vertices), np.asarray(tm.faces)
    q, _ = refine(v, f, vs, 4, 1.0)
    q, _ = guard(v / 96, q / 96, f)
    m = Mesh(q, f)
    q, info = clay.select(m, vs)
    obj = Mesh(q, f)
    print(
        k,
        info["selected"],
        info["initial_iou"],
        clay.measure(obj, vs),
        review(obj, refs),
        verify(obj, None),
        flush=True,
    )
    obj.save(root / f"clean{k}-{tag}.glb")
    models[k] = obj
    plot(f"freeform/clean-{tag}.png", models, ["front", 37, 125, -45], True)
