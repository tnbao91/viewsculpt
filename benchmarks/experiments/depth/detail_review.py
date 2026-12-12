"""Audit GLB output. Replay only the added optimizer when a frozen baseline is available."""

import csv
import json
import sys

import numpy as np
from freeform import Mesh, reference, root, samples, verify
from limb_transfer import truth
from lod_repair import issues
from sweep_probe import names, photo

import viewsculpt
from audit import plot
from viewsculpt.clay import measure
from viewsculpt.detail import refine_detail
from viewsculpt.metrics import score

out = root.parent / "detail" / "release"


def check(tag, replay):
    horse = tag in ["clean-up", "clean", "yaw", "roll", "stool", "double"]
    ref = truth(tag) if horse else reference(tag)
    baseline = (root.parent / "limbs" if horse else root) / f"pairs-{tag}.glb"
    print(tag, "reference", issues(ref)[1], flush=True)
    if not baseline.exists():
        print(tag, "no baseline", flush=True)
        return
    m = Mesh.load(baseline)
    if replay:
        assert "/detail/isolate/" in viewsculpt.__file__
        views = viewsculpt.prepare(
            {k: photo(*ref.render(k, 192)) for k in names}, 192, aligned=True
        )
        obj, report = refine_detail(m, views, measure(m, views))
        p = out / f"replay-{tag}.glb"
        obj.save(p)
        p.with_suffix(".json").write_text(json.dumps(report, indent=2, allow_nan=False))
    else:
        p = root / f"detail-{tag}.glb"
        report = json.loads(p.with_suffix(".json").read_text())["surface_detail"]
    print(
        tag,
        "replay" if replay else "full",
        report["selected"],
        report.get("fraction"),
        flush=True,
    )
    refs = dict(samples(ref))
    models = {"Reference": ref, "audit.16": m, "audit.17": Mesh.load(p)}
    assert np.array_equal(m.faces, models["audit.17"].faces)
    keys = ["iou", "depth_mae", "normal_deg", "detail_corr", "detail_mae", "edge_p95"]
    with (out / f"{tag}.csv").open("w") as h:
        w = csv.writer(h)
        w.writerow(["version", "group", "angle", "miss", "extra", *keys])
        for name, model in list(models.items())[1:]:
            rows = []
            for k, pair in samples(model):
                a, b = np.isfinite(refs[k][0]), np.isfinite(pair[0])
                q = score(refs[k], pair)
                row = [q[key] for key in keys]
                group = "input" if k in names else "novel"
                w.writerow([name, group, k, (a & ~b).sum(), (b & ~a).sum(), *row])
                if group == "novel":
                    rows.append(row)
            assert len(rows) == 12
            print(
                tag,
                name,
                verify(model, None),
                np.mean(rows, axis=0),
                "worst",
                min(r[0] for r in rows),
                flush=True,
            )
    plot(f"detail/release/{tag}.png", models, [37, 65, 125, -45], True)
    plot(f"detail/release/{tag}-input.png", models, names, True)


if __name__ == "__main__":
    assert sys.argv[1] in ("full", "replay")
    for t in sys.argv[2:]:
        check(t, sys.argv[1] == "replay")
