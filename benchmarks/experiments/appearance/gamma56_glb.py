"""Paired GLB and oblique camera measurements for the sRGB test."""

import csv
import sys

import numpy as np
from depth55 import names
from edge49_review import save
from gamma56_eval import inputs, root
from transfer_review import samples

from viewsculpt import Mesh
from viewsculpt.metrics import score
from viewsculpt.shadow_depth import reconstruct_panel

folder = root.parent / "gamma56" / sys.argv[1]
rows = []
worker = int(sys.argv[2])
for r in list(csv.DictReader((folder / "truth.csv").open()))[worker::4]:
    path = folder / r["id"]
    ref = dict(samples(Mesh.load(path / "ref.glb")))
    images = inputs(path, "srgb")
    cache = {}
    for method in ["linear", "auto", "srgb"]:
        row = dict(
            id=r["id"],
            count=r["count"],
            true=r["depth"],
            method=method,
            status="accepted",
            pred="",
            chosen="",
            detected="",
            depth="",
            normal="",
            mask="",
            worst="",
        )
        try:
            if method in cache:
                base = cache[method].copy()
                base["method"] = method
                row = base
                (path / f"{method}.glb").write_bytes((path / "auto.glb").read_bytes())
            else:
                mesh, report = reconstruct_panel(images, transfer=method)
                mesh.save(path / f"{method}.glb")
                obj = Mesh.load(path / f"{method}.glb")
                results = [
                    dict(
                        score(ref[k], v),
                        mask_xor=np.count_nonzero(
                            np.isfinite(ref[k][0]) ^ np.isfinite(v[0])
                        ),
                    )
                    for k, v in samples(obj)
                    if k not in names
                ]
                row.update(
                    pred=report["depth"],
                    chosen=report["transfer"],
                    detected=len(report["dividers"]),
                    depth=np.mean([a["depth_mae"] for a in results]),
                    normal=np.mean([a["normal_deg"] for a in results]),
                    mask=np.mean([a["mask_xor"] for a in results]),
                    worst=max(a["depth_mae"] for a in results),
                )
                if method == "auto" and report["transfer"] == "srgb":
                    cache["srgb"] = row
        except ValueError as e:
            row["status"] = str(e)
        rows.append(row)
    print(r["id"], [a["depth"] for a in rows[-3:]], flush=True)
    save(folder / f"glb-{worker}.csv", rows)
