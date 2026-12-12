"""Score the exported mesh on visible and hidden geometry."""

import csv
import shutil
import sys

import numpy as np
from basin_audit import draw
from grip_case import Mesh, pics, verify, viewsculpt
from grip_case import model as fixture
from grip_case import out as base
from hidden_score import distances, probes
from shell_frames import build
from transfer_review import names, samples

from viewsculpt import grip
from viewsculpt.images import prepare
from viewsculpt.metrics import score

out = base / "release"


def baseline(tag):
    orig = (
        base / "case.glb"
        if tag == "case"
        else base.parent / f"handle/release/{tag}.glb"
    )
    shutil.copyfile(orig, out / f"{tag}-before.glb")
    m = Mesh.load(orig)
    vs = prepare(pics(fixture(tag)), 192, aligned=True)
    b, info = grip.refine(m, vs)
    print(tag, info, flush=True)
    viewsculpt.Result(b, dict(grip=info, stage="audit.40 replay")).save(
        out / f"{tag}.glb"
    )


def compare(tag):
    objs = [
        fixture(tag),
        Mesh.load(out / f"{tag}-before.glb"),
        Mesh.load(out / f"{tag}.glb"),
    ]
    for m in objs:
        print(tag, verify(m, None))
    p, s = probes(objs[0], 91671, 100000)
    print(tag, "hidden", (~s).sum(), flush=True)
    data = [dict(samples(o)) for o in objs]
    b, m = objs[1:]
    for mesh in (b, m):
        dist = distances(mesh, p)
        print(
            tag,
            "visible,hidden,hidden_p95",
            dist[s].mean(),
            dist[~s].mean(),
            np.percentile(dist[~s], 95),
        )

    np.testing.assert_array_equal(b.faces, m.faces)
    v = b.vertices
    radius = (
        np.hypot(v[:, 0] - 0.119, v[:, 2] + 0.061)
        if tag == "case"
        else np.hypot(v[:, 0] + 0.163, v[:, 2] - 0.043)
    )
    core = radius < {"case": 0.402, "jug": 0.504}.get(tag, 0.453)
    np.testing.assert_array_equal(v[core], m.vertices[core])
    print(tag, "unchanged core", core.sum())
    rows = []
    for label, item, values in zip(
        ["before", "after"], objs[1:], data[1:], strict=True
    ):
        d = distances(item, p)
        q, _ = probes(item, 91671, 100000)
        reverse = distances(objs[0], q)
        print(
            tag,
            label,
            "distance, reverse, symmetric, p95",
            np.round(
                [
                    d.mean(),
                    reverse.mean(),
                    (d.mean() + reverse.mean()) / 2,
                    np.percentile(d, 95),
                ],
                5,
            ),
        )
        for k, truth in data[0].items():
            gt = truth[0]
            z = values[k][0]
            ok = np.isfinite(gt) & np.isfinite(z)
            rows.append(
                dict(
                    tag=tag,
                    view=k,
                    stage=label,
                    group="input" if k in names else "novel",
                    all_mae=abs(gt[ok] - z[ok]).mean(),
                    **score(truth, values[k]),
                )
            )
        for group in ["top", "input", "novel"]:
            sel = [
                r
                for r in rows
                if r["stage"] == label and group in (r["group"], r["view"])
            ]
            print(
                tag,
                label,
                group,
                np.round(
                    [
                        np.mean([r[key] for r in sel])
                        for key in ("iou", "all_mae", "depth_mae", "normal_deg")
                    ],
                    6,
                ),
                flush=True,
            )
    with (out / f"{tag}-scores.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    return objs, data


if __name__ == "__main__":
    assert "/grip/final/isolate/" in viewsculpt.__file__
    if sys.argv[1] == "draw":
        draw(sys.argv[2:], compare, out, "Audit.39", "Audit.40")
    else:
        for tag in sys.argv[1:]:
            baseline(tag)
            build(tag, compare, out)
