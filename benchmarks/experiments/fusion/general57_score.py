"""Re-open GLBs and score both supplied and withheld views."""

import sys
import time

import numpy as np
import trimesh
from edge49_review import save
from general57 import edge49_batch, images, names, root, tags
from research_geometry import reconstruct
from transfer_review import samples

from viewsculpt import Mesh, prepare
from viewsculpt.metrics import score
from viewsculpt.surface import conflicts


def audit(t, mode):
    d = root / t
    obj = Mesh.load(d / f"{mode}.glb")
    gt = Mesh.load(d / "truth.glb")
    ref = dict(samples(gt))
    rows = []
    for k, v in samples(obj):
        a = ref[k]
        rows.append(
            dict(
                tag=t,
                mode=mode,
                view=k,
                group="input" if k in names else "novel",
                xor=np.count_nonzero(np.isfinite(a[0]) ^ np.isfinite(v[0])),
                **score(a, v),
            )
        )
    save(d / f"{mode}-views.csv", rows)
    surface = trimesh.Trimesh(obj.vertices, obj.faces, process=False)
    bad, info = conflicts(obj.vertices, obj.faces)
    row = dict(
        tag=t,
        mode=mode,
        volume=surface.is_volume,
        parts=surface.body_count,
        euler=surface.euler_number,
        **info,
    )
    for group in ["input", "novel"]:
        for key in ["xor", "iou", "depth_mae", "normal_deg"]:
            row[group + "_" + key] = np.mean(
                [a[key] for a in rows if a["group"] == group]
            )
    save(d / f"{mode}-score.csv", [row])
    print(
        t,
        mode,
        row["parts"],
        row["euler"],
        len(bad),
        np.round(
            [
                row["input_xor"],
                row["novel_xor"],
                row["novel_depth_mae"],
                row["novel_normal_deg"],
            ],
            3,
        ),
        flush=True,
    )


def watch(worker):
    edge49_batch.install()
    end = time.monotonic() + 1000
    for t in tags[worker::3]:
        for v in prepare(images(t), 192, aligned=True):
            rgb = v.rgb.copy()
            rgb[~v.mask] = 230
            while not edge49_batch.key(rgb).exists():
                if time.monotonic() > end:
                    raise TimeoutError(t)
                time.sleep(1)
        for mode in ["standard", "support"]:
            path = root / t / f"{mode}.glb"
            if not path.exists():
                try:
                    result = reconstruct(images(t), size=192, aligned=True, fusion=mode)
                    result.save(path)
                except ValueError as e:
                    print(t, mode, e, flush=True)
                    continue
            audit(t, mode)


if __name__ == "__main__":
    watch(int(sys.argv[1]))
