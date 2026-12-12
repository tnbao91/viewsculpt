import json

from body_caps import estimates, fit_pair
from body_eval import report
from body_field import field
from body_mirror import detect
from body_probe import dest, inputs
from lod_repair import validate

from viewsculpt import Mesh


def run(second=False):
    src, views = inputs()
    info = detect(views)
    pair = next(estimates(src, views))
    params, geo, scores = fit_pair(src, views, pair)
    (dest / "fit.json").write_text(
        json.dumps(dict(params=params.tolist(), scores=scores, info=info), indent=2)
    )
    models = {"Prior": src}
    cases = [
        ("flush", 1.15, 6, 0.0),
        ("mid", 1.15, 6, 0.28),
        ("inside", 1.15, 6, 0.55),
        ("light", 0.8, 6, 0.28),
    ]
    if second:
        cases = [
            ("shallow", 1.25, 5, -0.38),
            ("minimal", 1.25, 5, -0.62),
            ("open", 1.25, 5, 0),
            ("open2", 1.75, 5, 0),
        ]
    for name, sigma, cut, inset in cases:
        try:
            m = field(
                src,
                info,
                sigma,
                cut,
                geo=geo,
                inset=inset,
                style="open" if name.startswith("open") else "plane",
            )
            path = dest / (name + ".glb")
            m.save(path)
            out = Mesh.load(path)
            validate(out, 2)
            models[name] = out
        except ValueError as e:
            print(name, str(e)[:280], flush=True)
    report(models, "second" if second else "paired")


if __name__ == "__main__":
    import sys

    run("--second" in sys.argv)
