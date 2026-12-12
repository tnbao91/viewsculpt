"""Audit discarded candidates and double occlusions outside the published package."""

import inspect

from axis62_run import edge49_batch, root, score, size, source
from research_maps import predict

from viewsculpt import axes, prepare
from viewsculpt.contour import errors, project
from viewsculpt.correspondence import agreement
from viewsculpt.multiview import topology

text = inspect.getsource(axes.fit).replace("if not 3 <= k <= 5:", "if not 2 <= k <= 5:")
text = text.replace(
    "width = np.median(widths)",
    """width = np.median(widths)
    if k==2:
        k=4
        width=width/1.89
    elif k<5 and np.mean(np.array(widths)>1.65*width)>.13:
        k+=1""",
)
scope = vars(axes).copy()
exec(text, scope)
edge49_batch.install()
score.root = root / "research"
for t in ["check-lean", "check-five", "check-flat"]:
    p = score.root / t
    p.mkdir(exist_ok=True)
    for suffix in ["truth.glb", "standard.glb", "standard-score.csv"]:
        if not (p / suffix).exists():
            (p / suffix).symlink_to((root / t / suffix).resolve())
    vs = prepare(source(t), size(t), aligned=True)
    for v in vs:
        predict(v, None)
    info = {}
    try:
        m = scope["fit"](vs, info)
        print(t, info, topology(m.vertices, m.faces), flush=True)
        for i in range(3):
            m = project(m, vs, steps=4, passes=6)
        print([int(x.sum()) for x in errors(m, vs)], agreement(m, vs), flush=True)
        m.save(p / "final.glb")
        score.audit(t, "final")
    except ValueError as e:
        print(t, e)
