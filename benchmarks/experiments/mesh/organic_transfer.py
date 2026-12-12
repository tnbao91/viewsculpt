"""Exercise the same installed wheel on prior non-scan development cases."""

import csv

import trimesh
from filter_trial import review
from fixtures import OUT, ROOT, photo
from lod_repair import issues
from model_audit import names
from research_geometry import reconstruct
from transfer_review import samples

import viewsculpt
from audit import plot
from viewsculpt import Mesh

root = ROOT / "audit/organic"
print(viewsculpt.__file__, flush=True)
assert "/isolate/" in viewsculpt.__file__
with (root / "release/transfer.csv").open("w") as stream:
    writer = csv.writer(stream)
    writer.writerow(
        [
            "tag",
            "mode",
            "components",
            "euler",
            "pairs",
            "meshlab",
            "iou",
            "depth",
            "normal",
            "detail_corr",
            "detail_mae",
            "level",
        ]
    )
    for tag in ("loop", "panel", "otter", "seal"):
        folder = root / tag
        folder.mkdir(exist_ok=True)
        gt = Mesh.load(OUT / tag / "truth.glb")
        refs = dict(samples(gt))
        models = {"Reference": gt}
        for mode in ("standard", "clay"):
            try:
                result = reconstruct(
                    {k: photo(*gt.render(k, 192)) for k in names},
                    size=192,
                    aligned=True,
                    fusion=mode,
                    check_surface=True,
                )
                m = Mesh.load(result.save(folder / (mode + ".glb")))
                tm = trimesh.Trimesh(m.vertices, m.faces, process=False)
                checks = issues(m)[1]
                row = [
                    tag,
                    mode,
                    tm.body_count,
                    tm.euler_number,
                    *checks.values(),
                    *review(m, refs),
                    result.report.get("clay", {}).get("selected"),
                ]
                print(row, flush=True)
                writer.writerow(row)
                stream.flush()
                models[mode] = m
            except ValueError as exc:
                print(tag, mode, exc, flush=True)
        plot(f"organic/release/{tag}-transfer.png", models, [37, -45, 125])
