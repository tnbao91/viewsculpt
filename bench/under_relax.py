from under_reflect import reflect

from viewsculpt import Mesh

if __name__ == "__main__":
    import json

    from fusion_report import summarize
    from inverse import calibrate
    from lod_repair import validate
    from under_eval import bottom, dest, inputs, truth
    from under_select import stats

    from audit import plot

    m, views = inputs("otter")
    p = json.loads((dest / "fits.json").read_text())["otter"]["profile"]
    gt = truth("otter")
    light = calibrate(m, views, True)[0][-2:]
    models = {"target": gt, "prior": m}
    for label, kwargs in [
        ("r10", dict(relax=10, mode="mean")),
        ("r40", dict(relax=40, mode="mean")),
        ("r80", dict(relax=80, mode="mean", extent=1.3)),
        ("r100", dict(relax=100, mode="upper")),
    ]:
        q = reflect(m, p, views, **kwargs)
        validate(q, 2)
        q.save(dest / ("otter-" + label + ".glb"))
        models[label] = q
    for name, q in models.items():
        if name == "target":
            continue
        r = stats(q, views, light)
        b = bottom(q, gt)
        g = summarize(q, gt)
        print(
            name,
            round(sum(r["loss"])),
            *[
                round(float(a), 4)
                for a in [
                    g["iou"],
                    g["depth_mae"],
                    g["normal_deg"],
                    b["base_z"],
                    b["base_angle"],
                    b["bottom_angle"],
                ]
            ],
            flush=True,
        )
    plot(
        "underside/relax.png",
        {
            k: Mesh((v.vertices - [0, -0.7, 0.12]) * 1.84, v.faces)
            for k, v in models.items()
        },
        ["bottom", "front", 60],
    )
