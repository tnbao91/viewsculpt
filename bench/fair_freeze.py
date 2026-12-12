from fair_probe import (
    Mesh,
    View,
    baseline,
    distances,
    fair,
    inner,
    interpolate,
    names,
    np,
    probes,
    target,
)

m = Mesh.load(baseline("wide"))
ref = target("wide")
vs = [View(k, None, np.isfinite(ref.render(k, 192)[0])) for k in names]
p, s = probes(ref, 3571, 70000)
p = p[~s]
N = interpolate(ref, p)
old = inner.freeze_conflicts
for args in [(0, 0, 0), (10, 0.85, 0.5), (10, 0.7, 1), (24, 0.8, 1), (40, 0.85, 1)]:
    inner.freeze_conflicts = lambda *a: fair(m, old(*a), *args)
    try:
        b, report = inner.refine(m, vs)
    except ValueError as exc:
        print(args, exc)
        continue
    d = distances(b, p)
    e = np.degrees(np.arccos(np.clip((N * interpolate(b, p)).sum(1), -1, 1)))
    print(
        args,
        report["local_retries"],
        np.round(
            [
                d.mean(),
                np.percentile(d, 95),
                e.mean(),
                np.percentile(e, 95),
                (e > 45).mean(),
            ],
            5,
        ),
        flush=True,
    )
