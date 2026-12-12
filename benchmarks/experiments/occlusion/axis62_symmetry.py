"""Audit discarded candidates and double occlusions outside the published package."""

import inspect

from axis62_run import edge49_batch, root, score, size, source
from research_maps import predict

from viewsculpt import axes, prepare
from viewsculpt.contour import errors, project
from viewsculpt.correspondence import agreement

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

edge49_batch.install()
t = "check-flat"
vs = prepare(source(t), size(t), aligned=True)
for v in vs:
    predict(v, None)
p = root / "research" / t
score.root = root / "research"
for name, pair in [("left", [1, 3, 0, 2]), ("right", [2, 0, 3, 1])]:
    scope = vars(axes).copy()
    exec(text.replace("min(permutations(range(k)), key=cost)", str(pair)), scope)
    m = scope["fit"](vs, {})
    for i in range(3):
        m = project(m, vs, steps=4, passes=6)
    print(name, [int(x.sum()) for x in errors(m, vs)], agreement(m, vs), flush=True)
    m.save(p / (name + ".glb"))
    score.audit(t, name)
