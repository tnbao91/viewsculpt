from sweep79_check import c, prepare
from sweep79_score import Mesh, local, np, root, samples, score, topology

from viewsculpt.rim_depth import recover

for t in [
    "Slant-base",
    "Tilted",
    "Screen",
    "Tilt-base",
    "SheenChairYaw-base",
    "SheenChairReverse-base",
    "SheenChairSide-base",
    "West-base",
    "Back-base",
]:
    p = root / t
    vs = prepare({k: p / (k + ".png") for k in c.names}, 192, aligned=True)
    m = Mesh.load(p / "before.glb")
    print(t, topology(m.vertices, m.faces), flush=True)
    try:
        q, r = recover(m, vs)
    except ValueError as e:
        print(e)
        continue
    print(r)
    q.save(p / "alt.glb")
    ref = Mesh.load(p / "truth.glb")
    s = [
        score(a, b)
        for (_, a), (_, b) in zip(list(samples(ref))[5:], list(samples(q))[5:])
    ]
    print(
        [float(np.mean([r[k] for r in s])) for k in ["depth_mae", "iou", "normal_deg"]]
    )
    print(np.nanmean(abs(local(q, t) - local(ref, t))[38:55, 60:130]), flush=True)
