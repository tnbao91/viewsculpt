import csv

from body_build import verify
from lod_repair import validate
from under_eval import bottom, cases, chart, dest, inputs, truth
from under_fair import solve
from under_profile import fit

from viewsculpt import Mesh


def run(label, settings):
    models = {}
    data = []
    for tag in cases:
        m, views = inputs(tag)
        gt = truth(tag)
        profile = fit(views)
        print(tag, profile, flush=True)
        models[tag] = {"target": gt, "prior": m}
        if profile:
            for key, opts in settings.items():
                try:
                    out = solve(m, profile, **opts)
                    path = dest / (tag + "-" + key + ".glb")
                    out.save(path)
                    out = Mesh.load(path)
                    verify(out, validate(m))
                    models[tag][key] = out
                except ValueError as e:
                    print(tag, key, str(e)[:120])
        for name, q in models[tag].items():
            if name == "target":
                continue
            row = bottom(q, gt)
            print(tag, name, *[round(float(a), 3) for a in row.values()], flush=True)
            data.append(dict(tag=tag, name=name, **row))
    with (dest / (label + ".csv")).open("w") as fp:
        w = csv.DictWriter(fp, fieldnames=data[0])
        w.writeheader()
        w.writerows(data)
    chart(models, label + ".png")


if __name__ == "__main__":
    run(
        "initial",
        {
            "smooth": dict(weight=0, strength=8, regularize=0.3, local=False),
            "fit": dict(weight=2, strength=4),
            "firm": dict(weight=6, strength=15, extent=0.14, regularize=0.6),
            "soft": dict(
                weight=0.6, strength=10, extent=0.18, regularize=0.3, local=False
            ),
        },
    )
