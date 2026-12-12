import json
import time

import numpy as np
import trimesh
from fixtures import OUT, N, photo
from research_geometry import reconstruct

from viewsculpt import Mesh
from viewsculpt.metrics import score


def inspect(tag, key):
    folder = OUT / tag
    obj = Mesh.load(folder / (key + ".glb"))
    truth = Mesh.load(folder / "truth.glb")
    out = {}
    for angle in ["front", "left", "back", 37]:
        a = truth.render(angle, N)
        b = obj.render(angle, N)
        out[str(angle)] = score(a, b)
        photo(*b).save(folder / f"{key}-{angle}.png")
        if tag == "seal" and angle == "front":

            def relief(z):
                x = (np.arange(N) - (N - 1) / 2) * 2 / N
                r = np.hypot(x[:, None], x)

                def level(lo, hi):
                    data = z[(r > lo) & (r < hi)]
                    return float(np.median(data[np.isfinite(data)]))

                return dict(
                    pocket=level(0.51, 0.52) - level(0, 0.24),
                    groove=level(0.51, 0.52) - level(0.555, 0.565),
                )

            out["depth_features"] = {"truth": relief(a[0]), "model": relief(b[0])}
    tm = trimesh.Trimesh(obj.vertices, obj.faces, process=False)
    out["watertight"] = bool(tm.is_watertight)
    out["triangles"] = len(obj.faces)
    return out


def run(tag, key, angles, **kw):
    folder = OUT / tag
    inputs = {a: folder / f"{a}.png" for a in angles}
    t = time.perf_counter()
    result = reconstruct(inputs, size=N, aligned=True, **kw)
    result.save(folder / (key + ".glb"))
    seconds = time.perf_counter() - t
    stats = inspect(tag, key)
    stats["seconds"] = seconds
    (folder / (key + "-metrics.json")).write_text(
        json.dumps(stats, indent=2, allow_nan=False)
    )
    print(
        tag,
        key,
        round(seconds, 1),
        stats["watertight"],
        *[
            tuple(
                round(stats[a][k] or 0, 3)
                for k in ["iou", "relative_depth_mae", "normal_deg", "detail_corr"]
            )
            for a in ["front", "37"]
        ],
        stats.get("depth_features", ""),
        flush=True,
    )


if __name__ == "__main__":
    for tag in ("seal", "loop", "otter"):
        run(tag, "base", ["front"], steps=0, model=None)
        run(tag, "one", ["front"])
        run(tag, "three", ["front", "left", "back"])
