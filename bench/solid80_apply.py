from solid80 import ROT, Mesh, old, root, tags, views
from solid80_cases import cases

from viewsculpt.contour import errors, project
from viewsculpt.multiview import topology
from viewsculpt.round_profile import extract, proposals, replace
from viewsculpt.surface import conflicts


def test(t):
    p = root / t if t in cases else old / t
    m = Mesh.load(p / ("base.glb" if t in cases else "ship.glb"))
    for name, b, x, e, cut, whole in proposals(views(p)):
        print(t, name, round(e, 2), cut, whole, flush=True)
        original = Mesh(m.vertices @ ROT[name].T, m.faces)

        def mismatch(m):
            return [int(z.sum()) for z in errors(m, b)]

        for shift in [2.7, 1.3, 4.4]:
            if whole:
                obj = extract(x)
                trial = Mesh(obj.vertices / 96, obj.faces)
            else:
                trial = replace(original, 192, x, cut, shift)
            try:
                types = topology(trial.vertices, trial.faces)
            except ValueError:
                continue
            if types[0] == 1 and not len(conflicts(trial.vertices, trial.faces)[0]):
                out = project(trial, b, steps=7, passes=3)
                print(
                    t,
                    topology(m.vertices, m.faces),
                    types,
                    mismatch(original),
                    mismatch(trial),
                    mismatch(out),
                    flush=True,
                )
                Mesh(out.vertices @ ROT[name], out.faces).save(
                    root / (t + "-trial.glb")
                )
                break
        break
    else:
        print(t, "skip")


if __name__ == "__main__":
    for t in list(cases) + tags:
        test(t)
