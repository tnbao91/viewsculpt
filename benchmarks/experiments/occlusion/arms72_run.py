import sys

from material71_blind import blind
from material71_cases import Mesh, images, root, score, tags, viewsculpt

from viewsculpt.extremity import frames, proposals, repair

score.root = root
for t in sys.argv[1:] or tags[::2] + blind + tags[1::2]:
    m = Mesh.load(root / t / "final.glb")
    vs = viewsculpt.prepare(images(t), 192, aligned=True)
    print(
        t,
        [
            (axes, len(p), p[0].round(1).tolist(), p[-1].round(1).tolist())
            for axes, p, w in proposals(frames(m, vs))
        ],
        flush=True,
    )
    b, info = repair(m, vs)
    if info:
        print(info, flush=True)
        b.save(root / t / "arms.glb")
        score.audit(t, "arms")
