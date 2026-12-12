import json

from detail81_run import dst
from solid80 import views
from solid80_score import Mesh, alltags, conflicts, np, paths, samples, score, topology

from viewsculpt.round_profile import refine

results = {}
for t in alltags:
    if t in ["Letter", "Chalk", "Inset", "Loop"]:
        continue
    ref, base, ship = paths(t)
    m, info = refine(Mesh.load(base), views(ref.parent))
    a = Mesh.load(ship)
    if np.array_equal(a.vertices, m.vertices) and np.array_equal(a.faces, m.faces):
        results[t] = "identical"
    else:
        gt = list(samples(Mesh.load(ref)))[5:]

        def measure(obj):
            assert not len(conflicts(obj.vertices, obj.faces)[0])
            topology(obj.vertices, obj.faces)
            vals = [score(u, v) for (_, u), (_, v) in zip(gt, list(samples(obj))[5:])]
            return [
                float(np.mean([q[k] for q in vals]))
                for k in ("depth_mae", "iou", "normal_deg")
            ]

        results[t] = [measure(a), measure(m)]
    print(t, results[t], flush=True)
    (dst / "release/regression.json").write_text(json.dumps(results, indent=2))
