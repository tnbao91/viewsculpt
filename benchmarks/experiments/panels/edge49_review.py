"""Score GLB exports against five fixed photos, 12 novel views and surface probes."""

import csv
import json
import shutil
import sys

import numpy as np
from body_build import verify
from edge49_case import Mesh, dst, images, model, out, reference, tags, viewsculpt
from hidden_score import distances, probes
from transfer_review import names, samples

from viewsculpt.metrics import score


def save(path, rows):
    with path.open("w") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


def run(t):
    a, b = [Mesh.load(out / f"{t}{suffix}.glb") for suffix in ["", "-full"]]
    info = json.loads((out / f"{t}-full.json").read_text()).get("contour", {})
    print(t, info, flush=True)
    np.testing.assert_array_equal(a.faces, b.faces)
    if not info.get("selected"):
        np.testing.assert_array_equal(a.vertices, b.vertices)
    shape = verify(b, None)
    print(t, shape, flush=True)
    gt = model(t)
    ext = reference(t)
    truth = dict(samples(gt))
    vs = viewsculpt.prepare(images(t), 192, aligned=True)
    p, visible = probes(ext, 72341, 100000)
    rows = []
    metrics = []
    err = {}
    for stage, m in [("before", a), ("after", b)]:
        d = distances(m, p)
        rev = distances(ext, probes(m, 72341, 100000)[0])
        data = dict(samples(m))
        mask = 0
        for v in vs:
            miss = np.isfinite(data[v.name][0]) ^ v.mask
            if stage == "before":
                err[v.name] = miss
            else:
                assert not (miss & ~err[v.name]).any()
            mask += int(miss.sum())
        for k, ref in truth.items():
            z = data[k][0]
            ok = np.isfinite(z) & np.isfinite(ref[0])
            rows.append(
                dict(
                    tag=t,
                    stage=stage,
                    view=k,
                    group="input" if k in names else "novel",
                    mask_xor=int((np.isfinite(z) ^ np.isfinite(ref[0])).sum()),
                    all_mae=np.abs(z[ok] - ref[0][ok]).mean(),
                    **score(ref, data[k]),
                )
            )
        novel = [
            row for row in rows if row["group"] == "novel" and row["stage"] == stage
        ]
        item = dict(
            tag=t,
            stage=stage,
            mask=mask,
            depth=np.mean([r["depth_mae"] for r in novel]),
            normal=np.mean([r["normal_deg"] for r in novel]),
            iou=np.mean([r["iou"] for r in novel]),
            sym=(d.mean() + rev.mean()) / 2,
            visible=d[visible].mean(),
            hidden=d[~visible].mean(),
            p95=np.percentile(d, 95),
            hidden_samples=int((~visible).sum()),
        )
        metrics.append(item)
        print(t, stage, np.round(list(item.values())[2:], 5), flush=True)
    save(dst / f"{t}-scores.csv", rows)
    save(dst / f"{t}-metrics.csv", metrics)
    shutil.copyfile(out / f"{t}.glb", dst / f"{t}-before.glb")
    shutil.copyfile(out / f"{t}-full.glb", dst / f"{t}.glb")
    (dst / f"{t}.json").write_text(json.dumps(dict(contour=info, mesh=shape), indent=2))


def summary():
    for label, outfile in [("scores", "views"), ("metrics", "summary")]:
        rows = []
        for t in tags:
            with (dst / f"{t}-{label}.csv").open() as f:
                rows.extend(csv.DictReader(f))
        save(dst / f"{outfile}.csv", rows)
        if label == "scores":
            assert len(rows) == len(tags) * 34
            for group in ["novel", "input"]:
                for k in ["iou", "depth_mae", "normal_deg", "all_mae", "mask_xor"]:
                    vals = np.array(
                        [float(r[k]) for r in rows if r["group"] == group]
                    ).reshape(len(tags), 2, -1)
                    d = vals[:, 1] - vals[:, 0]
                    print(
                        group,
                        k,
                        vals.mean((0, 2)),
                        vals.sum((0, 2)),
                        (d < -1e-6).sum(),
                        (d > 1e-6).sum(),
                        (abs(d) <= 1e-6).sum(),
                    )
        else:
            for k in ["mask", "depth", "normal", "sym", "visible", "hidden", "p95"]:
                v = np.array([float(r[k]) for r in rows]).reshape(-1, 2)
                print(
                    k,
                    v.mean(0),
                    "worse",
                    [t for t, (a, b) in zip(tags, v) if b > a + 1e-6],
                )


if __name__ == "__main__":
    assert "/edge49/final/isolate/" in viewsculpt.__file__
    if sys.argv[1] == "summary":
        summary()
    else:
        for t in sys.argv[1:]:
            run(t)
