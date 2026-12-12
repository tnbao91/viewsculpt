import sys

from light74_blind import Mesh, c, holdout, np, root

from viewsculpt.contour import errors
from viewsculpt.shadow import apply, fit, housing, observations, polygon, topology

for t in sys.argv[1:] or holdout:
    d = root / t
    if not (d / "standard.glb").exists():
        continue
    k, s, enc, h = holdout[t]
    m = Mesh.load(d / "standard.glb")
    vs = c.viewsculpt.prepare(c.images(t), 192, aligned=True)
    args = observations(vs, (k, *s), None if enc else d / "second.png")
    q, s, a, b = args
    try:
        opening, info = fit(a, b, q.mask, s)
        p = polygon(opening) * [1, -1]
        print(
            t,
            len(p),
            "area",
            np.sum(p[:, 0] * np.roll(p[:, 1], -1) - p[:, 1] * np.roll(p[:, 0], -1)) / 2,
            "housing",
            housing(vs, q) is not None,
            "topology",
            topology(m.vertices, m.faces),
            flush=True,
        )
        for v, er in zip(vs, errors(m, vs)):
            z = m.render(v.name, 192)[0]
            z1 = Mesh.load(d / "truth.glb").render(v.name, 192)[0]
            valid = np.isfinite(z) & np.isfinite(z1)
            if v is q:
                valid &= ~opening
            print(
                v.name,
                int(er.sum()),
                np.round(np.percentile(abs(z[valid] - z1[valid]), [50, 90, 99]), 2),
            )
        obj, stats = apply(m, vs, args)
        print(stats, flush=True)
        if stats["selected"]:
            obj.save(d / "trial.glb")
    except ValueError as e:
        print(t, e)
