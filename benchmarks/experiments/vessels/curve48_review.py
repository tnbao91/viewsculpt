"""Score the exported mesh on visible and hidden geometry."""

import csv
import json
import shutil
import sys

import numpy as np
from basin_audit import draw
from curve48_case import Mesh, verify, viewsculpt
from curve48_case import baseline as source_path
from curve48_case import model as fixture
from curve48_case import out as base
from hidden_score import distances, probes
from transfer_review import names, samples

from viewsculpt.metrics import score

out = base / "release"


def baseline(tag):
    source = source_path(tag)
    full = base / f"{tag}-full.glb"
    shutil.copyfile(source, out / f"{tag}-before.glb")
    shutil.copyfile(full, out / f"{tag}.glb")
    report = json.loads(full.with_suffix(".json").read_text())
    info = report.get("curve", dict(selected=False, reason="Earlier repair selected"))
    print(tag, info, flush=True)
    (out / f"{tag}.json").write_text(json.dumps(dict(curve=info), indent=2))
    if not info["selected"]:
        m, b = Mesh.load(source), Mesh.load(full)
        np.testing.assert_array_equal(m.vertices, b.vertices)
        np.testing.assert_array_equal(m.faces, b.faces)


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

    print(
        tag,
        "Euler truth before after",
        [len(o.vertices) - len(o.faces) // 2 for o in objs],
    )
    if tag == "tab":
        assert len(m.vertices) - len(m.faces) // 2 == 2
    for name in names:
        mask = np.isfinite(data[0][name][0])
        d = [(mask ^ np.isfinite(v[name][0])).sum().item() for v in data[1:]]
        print(tag, name, "mask", d)
        assert d[1] <= d[0]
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
    assert "/curve48/final/isolate/" in viewsculpt.__file__
    if sys.argv[1] == "draw":
        draw(sys.argv[2:], compare, out, "Audit.47", "Audit.48")
    else:
        for tag in sys.argv[1:]:
            baseline(tag)
            compare(tag)
