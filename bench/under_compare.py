import csv
import json

from body_build import verify
from lod_repair import validate
from under_eval import bottom, cases, chart, dest, inputs, truth
from under_solid import insert, warp

from viewsculpt import Mesh


def run():
    rows = []
    models = {}
    data = json.loads((dest / "fits.json").read_text())
    for tag in cases:
        m, views = inputs(tag)
        profile = data[tag]["profile"]
        gt = truth(tag)
        models[tag] = {"target": gt, "prior": m}
        for key, fn, opts in [
            ("projection", warp, dict(lift=0.52)),
            ("union", insert, {}),
            ("shrink", insert, dict(shrink=1.0)),
            ("cut", insert, dict(cut=1.0)),
            ("high", insert, dict(cut=1.3)),
        ]:
            if tag == "otter" and fn == insert:
                continue
            try:
                out = fn(m, profile, views, **opts)
                path = dest / (tag + "-" + key + ".glb")
                out.save(path)
                out = Mesh.load(path)
                verify(out, validate(m))
                models[tag][key] = out
            except ValueError as e:
                print(tag, key, str(e)[:120], flush=True)
        for name, q in models[tag].items():
            if name == "target":
                continue
            row = bottom(q, gt)
            print(tag, name, *[round(float(a), 3) for a in row.values()], flush=True)
            rows.append(dict(tag=tag, name=name, **row))
    with (dest / "shape.csv").open("w") as fp:
        w = csv.DictWriter(fp, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    chart(models, "shape.png")


if __name__ == "__main__":
    run()
