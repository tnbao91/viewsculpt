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
    curve[:, 3] = np.maximum(curve[:, 3], curve[-1, 3] * 0.84)
    np.savetxt(dest / "hybrid.csv", curve, delimiter=",")
    models = {"Prior": src}
    for name, sigma, ball in [
        ("joined", 1.2, 1.6),
        ("clean", 1.45, 1.8),
        ("small", 0.95, 1.5),
    ]:
        try:
            m = field(
                src,
                info,
                sigma,
                geo=geo,
                style="open",
                mode="hybrid",
                cutoff=4,
                curve=curve,
                ball=ball,
            )
            path = dest / (name + ".glb")
            m.save(path)
            out = Mesh.load(path)
            validate(out, 2)
            models[name] = out
        except ValueError as e:
            print(name, str(e)[:280], flush=True)
    report(models, "join")


if __name__ == "__main__":
    run()
