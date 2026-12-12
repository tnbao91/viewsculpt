from rings68_cases import images, known, stress

from viewsculpt import prepare
from viewsculpt.revolution import profile
from viewsculpt.vessel import fit, frustum, lathe
from viewsculpt.vessel_rings import choose

if __name__ == "__main__":
    for t in [*stress, *known]:
        vs = prepare(images(t), 192, aligned=True)
        q = {}
        try:
            choose(vs, frustum(profile(vs)[1]), q, fit, lathe)
            print(
                t,
                q.get("outer"),
                q.get("inner"),
                q["depth"],
                round(q["holdout"], 2),
                round(q["alt_error"], 2),
                q["holdout"] < min(3, 0.85 * q["alt_error"]),
                flush=True,
            )
        except ValueError as e:
            print(t, e)
