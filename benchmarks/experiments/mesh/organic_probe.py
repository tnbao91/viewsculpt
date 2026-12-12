import sys

from inverse import optimize
from inverse_refine import regular
from lod_repair import fix, issues, validate
from organic_data import Mesh, names, root
from warp_build import masks

from viewsculpt import prepare
from viewsculpt.surface import guard


def trial(tag):
    folder = root / tag
    v, big = [
        prepare({k: folder / (k + ".png") for k in names}, size, aligned=True)
        for size in [192, 384]
    ]
    m = Mesh.load(folder / "auto/start.glb")
    base = fix(m)[0]
    print(tag, validate(base), masks(base, v)[1], flush=True)
    for steps, length in [(16, 0.014), (6, 0.011), (2, 0.009)]:
        try:
            obj = regular(base, steps, length)
            print("regular", steps, len(obj.faces), issues(obj)[1], flush=True)
            res = optimize(
                obj,
                big,
                steps=40,
                rate=0.34,
                tether=0.045,
                pooled=True,
                grazing=True,
                edge_weight=550.0,
            )
            pos, log = guard(obj.vertices, res.vertices, res.faces)
            result = Mesh(pos, res.faces)
            print(
                tag,
                steps,
                log["changed"],
                log["fallback"],
                issues(result)[1],
                validate(result),
                masks(result, v)[1],
                flush=True,
            )
            result.save(folder / f"guard-{steps}.glb")
        except ValueError as e:
            print(str(e)[:120], flush=True)


for t in sys.argv[1:]:
    trial(t)
