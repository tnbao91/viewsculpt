from bridge_trial import (
    Mesh,
    field,
    inputs,
    lifted,
    marching_cubes,
    nd,
    np,
    plot,
    reference,
    restore,
    review,
    samples,
    trimesh,
)

ref = reference("horse-up")
vs = list(inputs(ref).values())
a = field(vs)
hull = np.ones_like(a, bool)
for view in vs:
    hull &= lifted(view.mask, view.R)
b = restore(a, hull)
refs = dict(samples(ref))
models = {"Reference": ref}
inside = nd.distance_transform_edt(b > 0)
for k in (0, 2, 2.5, 3, 3.5):
    c = (
        b
        if not k
        else np.minimum(
            b, nd.gaussian_filter(k + 0.5 - nd.distance_transform_edt(inside < k), 0.75)
        )
    )
    v, f, *_ = marching_cubes(
        np.copysign(np.maximum(abs(c), 0.002), c), 0, allow_degenerate=False
    )
    tm = trimesh.Trimesh((v.astype(float) - 95.5) / 96, f, process=False)
    if tm.volume < 0:
        tm.invert()
    obj = Mesh(tm.vertices, tm.faces)
    print(
        k,
        tm.body_count,
        tm.euler_number,
        review(obj, refs),
        [(int(np.sum((b > 0).any(j) & ~(c > 0).any(j)))) for j in range(3)],
        flush=True,
    )
    models[str(k)] = obj
plot("freeform/open.png", models, ["front", 37, 125, -45], True)
