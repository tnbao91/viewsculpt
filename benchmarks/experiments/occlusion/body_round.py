import numpy as np
from body_caps import estimates, fit_pair
from body_eval import report
from body_field import field
from body_mirror import detect
from body_probe import dest, inputs
from body_sweep import solve
from lod_repair import validate

from viewsculpt import Mesh


def run():
    src, views = inputs()
    info = detect(views)
    pair = next(estimates(src, views))
    params, geo, scores = fit_pair(src, views, pair)
    curve = solve(views, info)
    np.savetxt(dest / "sweep.csv", curve, delimiter=",")
    models = {"Prior": src}
    for name, sigma, ball in [
        ("tube", 1.25, 1.12),
        ("broad", 1.25, 1.55),
        ("soft", 1.65, 1.65),
        ("fine", 0.85, 1.65),
    ]:
        try:
            m = field(src, info, sigma, geo=geo, style="open", curve=curve, ball=ball)
            path = dest / (name + ".glb")
            m.save(path)
            out = Mesh.load(path)
            validate(out, 2)
            models[name] = out
        except ValueError as e:
            print(name, str(e)[:280], flush=True)
    report(models, "round")


if __name__ == "__main__":
    run()
