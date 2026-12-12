"""Independent region scoring of saved GLBs. Labels never enter part fitting."""

import csv

import numpy as np
import trimesh
from fusion_report import summarize
from lod_repair import issues, validate
from part_report import dest
from part_trial import src
from signal_audit import detail, target

from audit import plot
from viewsculpt import Mesh


def regions(obj):
    tm = trimesh.Trimesh(obj.vertices, obj.faces, process=False)
    groups = dict(eyes=[], nose=[], knot=[])
    for c in trimesh.graph.connected_components(
        tm.face_adjacency, nodes=np.arange(len(tm.faces))
    ):
        if len(c) != 1656:
            continue
        x, y, z = tm.triangles_center[c].mean(0)
        if y > 0.39:
            groups["eyes"].extend(c)
        elif z > 0.56:
            groups["nose"].extend(c)
        elif -0.115 < y < 0:
            groups["knot"].extend(c)
    assert [len(x) // 1656 for x in groups.values()] == [4, 1, 1]
    return {k: Mesh(obj.vertices, obj.faces[g]) for k, g in groups.items()}


def main():
    gt = target()[0]
    parts = regions(gt)
    models = {
        "Previous": src,
        "Full": Mesh.load(dest / "cli/full.glb"),
        "80k": Mesh.load(dest / "cli/reduced.glb"),
    }
    with (dest / "scores.csv").open("w") as f:
        w = None
        for name, m in models.items():
            validate(m, 2)
            assert not issues(m)[0].size
            stats = summarize(m, gt)
            print(name, len(m.faces), stats, flush=True)
            for a in ["front", 37, -40, 52, -52, 18, -18, 63, -63]:
                z, n = gt.render(a, 384)
                d, p = m.render(a, 384)
                fg = np.isfinite(z)
                row = dict(
                    name=name,
                    angle=a,
                    faces=len(m.faces),
                    **stats,
                    line=detail((d, p), 384, a)["line_corr"],
                )
                masks = {
                    k: fg & np.isclose(part.render(a, 384)[0], z, atol=1e-4, rtol=0)
                    for k, part in parts.items()
                }
                from scipy.ndimage import binary_dilation

                masks["rim"] = (
                    binary_dilation(masks["eyes"], iterations=4) & fg & ~masks["eyes"]
                )
                for k, mask in masks.items():
                    valid = mask & np.isfinite(d)
                    row[k + "_coverage"] = (
                        valid.sum() / mask.sum() if mask.any() else None
                    )
                    row[k + "_angle"] = (
                        np.rad2deg(
                            np.arccos(np.clip((p[valid] * n[valid]).sum(1), -1, 1))
                        ).mean()
                        if valid.any()
                        else None
                    )
                    row[k + "_z"] = (
                        abs(d[valid] - z[valid]).mean() if valid.any() else None
                    )
                if w is None:
                    w = csv.DictWriter(f, fieldnames=row)
                    w.writeheader()
                w.writerow(row)
    compare = {"Reference": gt, "Previous": src, "New 80k": models["80k"]}
    plot(
        "parts/compare.png",
        {
            k: Mesh((m.vertices - np.array([-0.065, 0.375, 0])) * 1.67, m.faces)
            for k, m in compare.items()
        },
        ["front", 37, -40],
    )
    plot("parts/full.png", compare, [-18, 52, 125])


if __name__ == "__main__":
    main()
