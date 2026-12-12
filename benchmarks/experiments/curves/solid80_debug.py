import sys

from solid80 import Mesh, views
from solid80_score import paths

from viewsculpt.contour import errors
from viewsculpt.multiview import topology
from viewsculpt.round_profile import proposals, replace
from viewsculpt.surface import conflicts

for t in sys.argv[1:]:
    truth, base, _ = paths(t)
    vs = views(truth.parent)
    m = Mesh.load(base)
    print(t, topology(m.vertices, m.faces))
    for name, b, p, e, cut, whole in proposals(vs):
        for shift in [0.19, -0.27, 0.42]:
            try:
                q, count = replace(m, 192, p, cut, shift, b)
                print(
                    shift,
                    topology(q.vertices, q.faces),
                    conflicts(q.vertices, q.faces)[1],
                    [int(x.sum()) for x in errors(q, b)],
                )
            except ValueError as e:
                print(e)
        break
