"""Measurements on reloaded files. Component IDs for scoring only."""

import csv

import numpy as np
import trimesh
from fusion_report import summarize
from inverse_trial import dest
from lod_repair import issues, validate
from model_audit import ROOT
from relight import test
from signal_audit import region, target

from audit import plot
from viewsculpt import Mesh


def eyes(obj):
    tm = trimesh.Trimesh(obj.vertices, obj.faces, process=False)
    ids = []
    for c in trimesh.graph.connected_components(
        tm.face_adjacency, nodes=np.arange(len(tm.faces))
    ):
        if len(c) == 1656 and tm.triangles_center[c, 1].mean() > 0.39:
            ids.extend(c)
    assert len(ids) == 4 * 1656
    return Mesh(obj.vertices, obj.faces[ids])


def main():
    truth = target()[0]
    eye = eyes(truth)
    models = {
        "Reference": truth,
        "Rounded": Mesh.load(ROOT / "audit/lod/rounded-1100.glb"),
    }
    for name in [
        "wide",
        "pass-16-0",
        "pass-16-1",
        "pass-16-2",
        "pass-64-2",
        "both-16-2",
        "firm-16-2",
    ]:
        if (dest / f"{name}.glb").exists():
            models[name] = Mesh.load(dest / f"{name}.glb")
    with (dest / "stats.csv").open("w") as file:
        w = None
        for name, m in models.items():
            if name == "Reference":
                continue
            validate(m, 2)
            if issues(m)[0].size:
                raise ValueError(name)
            row = dict(name=name, faces=len(m.faces), **summarize(m, truth))
            for a in ["front", 37, -40, 18, -18, 52, -52]:
                mask, (z, p), _ = region(384, a)
                obs = m.render(a, 384)
                stats = test(m, a)
                for k in ["line_corr", "lines_mae", "overall_mae"]:
                    row[f"{a}_{k}"] = stats[k]
                seen = np.isclose(
                    eye.render(a, 384)[0], z, atol=1e-4, rtol=0
                ) & np.isfinite(z)
                for part, ref in [("eye", seen), ("line", mask)]:
                    valid = ref & np.isfinite(obs[0])
                    delta = obs[0][valid] - z[valid]
                    for k, x in dict(
                        coverage=valid.sum() / ref.sum(),
                        mae=abs(delta).mean(),
                        bias=np.median(delta),
                        angle=np.rad2deg(
                            np.arccos(np.clip((obs[1][valid] * p[valid]).sum(1), -1, 1))
                        ).mean(),
                    ).items():
                        row[f"{a}_{part}_{k}"] = x
            if w is None:
                w = csv.DictWriter(file, fieldnames=row)
                w.writeheader()
            w.writerow(row)
            print(
                name,
                *[
                    round(row[k], 3)
                    for k in [
                        "iou",
                        "normal_deg",
                        "front_eye_angle",
                        "37_eye_angle",
                        "-40_eye_angle",
                        "front_line_bias",
                        "front_line_corr",
                        "37_line_corr",
                        "-40_line_corr",
                    ]
                ],
                flush=True,
            )
    selected = {
        k: v
        for k, v in models.items()
        if k in ["Reference", "Rounded", "pass-16-2", "firm-16-2"]
    }
    plot(
        "inverse/close.png",
        {
            k: Mesh((o.vertices - np.array([-0.065, 0.375, 0])) * 1.67, o.faces)
            for k, o in selected.items()
        },
        ["front", 37, -40],
    )
    plot("inverse/full.png", selected, [18, -52, 125])


if __name__ == "__main__":
    main()
