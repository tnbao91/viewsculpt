"""Run audit.37 selection on the captured proposal, then verify both GLBs."""

import csv
import sys

import numpy as np
from basin_audit import draw
from hidden_score import distances, probes
from robust_full import Mesh, basin, fixture, knobs, out, pics, verify, viewsculpt
from shell_frames import build
from transfer_review import names, samples

from viewsculpt.images import prepare
from viewsculpt.metrics import score


def baseline(tag):
    assert "/patch/final/isolate/" in viewsculpt.__file__
    m = Mesh.load(out.parent / f"{tag}-raw.glb")
    vs = prepare(pics(fixture(tag)), 192, aligned=True)
    try:
        b, info = basin.solve(m, vs)
    except ValueError as err:
        b = m
        info = dict(selected=False, reason=str(err))
    if tag == "stud":
        old = Mesh.load(out.parents[1] / "patch/release/stud.glb")
        np.testing.assert_array_equal(old.vertices.astype("f"), b.vertices.astype("f"))
        np.testing.assert_array_equal(old.faces, b.faces)
    viewsculpt.Result(b, dict(basin=info, stage="paired .37")).save(
        out / f"{tag}-before.glb"
    )
    print(tag, info, flush=True)


def compare(tag):
    objs = [
        fixture(tag),
        Mesh.load(out / f"{tag}-before.glb"),
        Mesh.load(out / f"{tag}.glb"),
    ]
    for m in objs:
        print(tag, verify(m, 2))
    p, s = probes(objs[0], 91671, 100000)
    print(tag, "hidden", (~s).sum(), flush=True)
    data = [dict(samples(o)) for o in objs]
    b, m = objs[1:]
    np.testing.assert_array_equal(b.faces, m.faces)
    for dx, dz in knobs[tag]:
        center = (
            [0.035 + dx, 0.035, -0.075 + dz]
            if tag == "cone"
            else [0.078 + dx, -0.045, 0.051 + dz]
        )
        near = np.linalg.norm(b.vertices - center, axis=1) < 0.089
        region = p[np.linalg.norm(p - center, axis=1) < 0.089]
        local = distances(m, region)
        np.testing.assert_allclose(distances(b, region), local, atol=1e-6)
        print(
            tag,
            "local samples, mean, p95",
            len(local),
            local.mean(),
            np.percentile(local, 95),
        )
        assert near.any()
        np.testing.assert_array_equal(b.vertices[near], m.vertices[near])
        print(
            tag,
            "locked",
            near.sum(),
            "changed",
            np.any(b.vertices != m.vertices, axis=1).sum(),
        )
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
    if sys.argv[1] == "draw":
        draw(sys.argv[2:], compare, out, "Audit.37", "Audit.38")
    else:
        for tag in sys.argv[2:]:
            if sys.argv[1] == "baseline":
                baseline(tag)
            else:
                build(tag, compare, out)
