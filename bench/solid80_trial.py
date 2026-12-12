from solid80 import ROT, Mesh, fit, frames, inclined, np, old, root, tags, views

from viewsculpt.contour import errors, project
from viewsculpt.multiview import topology
from viewsculpt.round_profile import replace
from viewsculpt.surface import conflicts


def test(t):
    p = old / t
    m = Mesh.load(p / "ship.glb")
    for name, b, start, cut, width in frames(views(p), max_ratio=1):
        line = inclined(b, cut, width)
        if line is None:
            continue
        if np.nonzero(b[1].mask[:cut])[1].mean() > 96:
            continue
        x, e = fit(*b[:2], cut, line[1] - line[0])
        if e > 0.22:
            continue
        original = Mesh(m.vertices @ ROT[name].T, m.faces)
        trials = []

        def mismatch(m):
            return [int(z.sum()) for z in errors(m, b)]

        for shift in [2.7, 1.3, 4.4]:
            trial = replace(original, 192, x, cut, shift)
            try:
                types = topology(trial.vertices, trial.faces)
            except ValueError:
                continue
            trials.append(
                (
                    shift,
                    types,
                    len(conflicts(trial.vertices, trial.faces)[0]),
                    mismatch(trial),
                )
            )
            if types[0] == 1 and not trials[-1][2]:
                out = project(trial, b, steps=4, passes=3)
                print(
                    t,
                    topology(m.vertices, m.faces),
                    mismatch(original),
                    trials,
                    mismatch(out),
                )
                Mesh(out.vertices @ ROT[name], out.faces).save(root / (t + ".glb"))
                break
        else:
            print(t, "failed", trials)
        break


if __name__ == "__main__":
    for t in tags:
        test(t)
