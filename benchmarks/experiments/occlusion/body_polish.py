from body_eval import report
from body_guard import accept, check
from body_mirror import detect, ramp
from body_probe import OUT, dest, inputs, names
from inverse import optimize
from lod_repair import fix, validate

from viewsculpt import Mesh, prepare


def polish(m, views, steps, rate, tether):
    weights = ramp((-m.vertices[:, 1] * 96 + 1) / 6)
    result = optimize(
        m, views, steps=steps, rate=rate, tether=tether, pooled=True, mobility=weights
    )
    return fix(result)[0]


def run():
    src, views = inputs()
    info = detect(views)
    ref = check(src, views, info)
    m = Mesh.load(dest / "small.glb")
    validate(m, 2)
    print(check(m, views, info), flush=True)
    models = {"Prior": src, "small": m}
    big = prepare({k: OUT / "otter" / f"{k}.png" for k in names}, 384, aligned=True)
    for name, steps, rate, tether in [
        ("gentle", 22, 0.2, 0.1),
        ("long", 48, 0.24, 0.09),
        ("smooth", 42, 0.18, 0.21),
    ]:
        try:
            result = polish(m, big, steps, rate, tether)
            path = dest / (name + ".glb")
            result.save(path)
            out = Mesh.load(path)
            validate(out, 2)
            score = check(out, views, info)
            print(name, accept(ref, score), score, flush=True)
            models[name] = out
        except ValueError as e:
            print(name, e, flush=True)
    report(models, "polish")


if __name__ == "__main__":
    run()
