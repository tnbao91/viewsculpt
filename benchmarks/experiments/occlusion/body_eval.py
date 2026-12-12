import csv

import numpy as np
from body_mirror import detect, mirror
from body_probe import dest, grid, inputs
from fusion_report import summarize
from lod_repair import issues, validate
from signal_audit import target

from audit import plot
from viewsculpt import Mesh

angles = [
    "front",
    "left",
    "right",
    "back",
    25,
    55,
    75,
    105,
    125,
    155,
    -35,
    -65,
    -115,
    -145,
]


def evaluate(m, gt):
    stats = summarize(m, gt)
    rows = []
    for angle in angles:
        z, p = gt.render(angle, 192)
        d, q = m.render(angle, 192)
        body = np.arange(192)[:, None] >= 98
        a = np.isfinite(z) & body
        b = np.isfinite(d) & body
        valid = a & b
        err = abs(z[valid] - d[valid])
        normal = np.degrees(np.arccos(np.clip((p[valid] * q[valid]).sum(1), -1, 1)))
        row = dict(
            angle=angle,
            **stats,
            body_iou=valid.sum() / (a | b).sum(),
            body_depth=err.mean(),
            p95=np.percentile(err, 95),
            over20=(err > 20).sum(),
            body_angle=normal.mean(),
            sharp=(normal > 35).mean(),
        )
        rows.append(row)
    return rows


def report(models, folder):
    gt = target()[0]
    t = grid(gt, 192, 98, 176)
    with (dest / (folder + ".csv")).open("w") as file:
        writer = None
        for name, m in models.items():
            validate(m, 2)
            assert not issues(m)[0].size
            rows = evaluate(m, gt)
            g = grid(m, 192, 98, 176)
            extra = (g & ~t).sum()
            missing = (t & ~g).sum()
            for r in rows:
                data = dict(name=name, extra=extra, missing=missing, **r)
                if writer is None:
                    writer = csv.DictWriter(file, fieldnames=data)
                    writer.writeheader()
                writer.writerow(data)
            print(
                name,
                extra,
                missing,
                *[
                    round(np.mean([r[k] for r in rows]), 4)
                    for k in [
                        "iou",
                        "normal_deg",
                        "body_iou",
                        "body_depth",
                        "body_angle",
                        "over20",
                        "sharp",
                    ]
                ],
                flush=True,
            )
        plot(
            f"body/{folder}.png",
            {
                k: Mesh((m.vertices - [0, -0.45, 0]) * 1.2, m.faces)
                for k, m in {"Reference": gt, **models}.items()
            },
            ["front", 55, 125, -55],
        )


if __name__ == "__main__":
    src, views = inputs()
    info = detect(views)
    print(info, flush=True)
    models = {"Prior": src}
    for name, opts in [
        ("trim", dict(trim=True)),
        ("mirror", {}),
        ("soft", dict(sigma=3)),
        ("narrow", dict(extension=0.06)),
    ]:
        path = dest / (name + ".glb")
        m = mirror(src, info, **opts)
        m.save(path)
        models[name] = Mesh.load(path)
    report(models, "first")
