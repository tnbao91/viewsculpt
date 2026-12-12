"""Test whether a floating tip can serve as evidence for the missing middle."""

from arms72_data import Mesh, c, root, tm

from viewsculpt import extremity
from viewsculpt.extremity import frames, proposals, repair


def link(t):
    m = Mesh.load(root / t / "final.glb")
    vs = c.viewsculpt.prepare(c.images(t), 192, aligned=True)
    parts = tm.Trimesh(m.vertices, m.faces, process=False).split(only_watertight=False)
    main = max(parts, key=lambda x: x.volume)
    body = Mesh(main.vertices, main.faces)
    planes = frames(body, vs)
    for a, g in [planes[k] for k in ((0, 1), (0, 2), (1, 2))]:
        g[g >= g.max() - 5.5] = 0
    print([(axes, p[0], p[-1]) for axes, p, w in proposals(planes)])
    # Union with the intact geometry. Measure residuals against that same mesh.
    extremity.frames = lambda *_: planes
    try:
        b, info = repair(m, vs)
    finally:
        extremity.frames = frames
    print(info)
    if info:
        b.save(root / t / "link.glb")
        c.score.root = root
        c.score.audit(t, "link")


if __name__ == "__main__":
    link("Chime")
