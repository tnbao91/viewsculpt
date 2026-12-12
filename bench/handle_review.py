"""Score the exported mesh on visible and hidden geometry."""

import csv
import json
import shutil
import sys

import numpy as np
from basin_audit import draw
from handle_case import Mesh, pics, verify, viewsculpt
from handle_case import model as fixture
from handle_case import out as base
from hidden_score import distances, probes
from shell_frames import build
from transfer_review import names, samples

from viewsculpt import basin
from viewsculpt.images import prepare
from viewsculpt.metrics import score

out = base / "release"


def baseline(tag):
    report = json.loads((base / f"{tag}.json").read_text())
    assert not report["basin"]["selected"]
    shutil.copyfile(base / f"{tag}.glb", out / f"{tag}-before.glb")
    m = Mesh.load(base / f"{tag}.glb")
    vs = prepare(pics(fixture(tag)), 192, aligned=True)
    try:
        b, info = basin.solve(m, vs)
    except ValueError as exc:
        b, info = m, dict(selected=False, reason=str(exc))
    print(tag, info, flush=True)
    viewsculpt.Result(b, dict(basin=info, stage="audit.39 replay")).save(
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

    def exterior(mesh):
        v = mesh.vertices
        return set(
            map(
                tuple,
                v[
                    np.hypot(v[:, 0] + 0.163, v[:, 2] - 0.043)
                    > (0.51 if tag == "jug" else 0.46)
                ],
            )
        )

    assert exterior(m) == exterior(b)
    print(tag, "attachment vertices", len(exterior(m)))
    for key in names:
        if key == "top":
            continue
        u, v = data[1][key][0], data[2][key][0]
        ok = np.isfinite(u)
        np.testing.assert_array_equal(ok, np.isfinite(v))
        print(tag, key, "max shift", abs(u[ok] - v[ok]).max())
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
    assert "/handle/final/isolate/" in viewsculpt.__file__
    if sys.argv[1] == "draw":
        draw(sys.argv[2:], compare, out, "Audit.38", "Audit.39")
    else:
        for tag in sys.argv[1:]:
            baseline(tag)
            build(tag, compare, out)
