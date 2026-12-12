import csv
import json
import time

from albedo77_refs import cameras
from link78 import Mesh, np, old, root, source
from link78_run import extra, order
from link78_transfer import tests
from planes73_metrics import save
from transfer_review import samples

from viewsculpt.mesh import raster
from viewsculpt.metrics import score
from viewsculpt.multiview import topology
from viewsculpt.surface import conflicts

dst = root / "release"
tags = order + list(tests)


def reference(t):
    return (
        root / t / "truth.glb"
        if t in tests
        else (source if t != "WaterBottle-base" else root.parent / "light64/materials")
        / extra.get(t, t)
        / "truth.glb"
    )


def report():
    rows = []
    details = []
    prior = {
        r["tag"]: r
        for r in csv.DictReader((old / "release/summary.csv").open())
        if r["mode"] == "revised"
    }
    for t in tags:
        p = root / t
        for _ in range(480):
            if (p / "revised.json").exists():
                break
            time.sleep(1)
        same = (p / "standard.glb").read_bytes() == (p / "revised.glb").read_bytes()
        info = json.loads((p / "revised.json").read_text()).get("links", {})
        gt = Mesh.load(reference(t))
        for mode in ["standard", "revised"]:
            m = Mesh.load(p / (mode + ".glb"))
            parts, holes = topology(m.vertices, m.faces)
            bad, stats = conflicts(m.vertices, m.faces)
            assert not len(bad)
            if same and t in prior:
                avg = {k: float(prior[t][k]) for k in ["depth", "iou", "mae"]}
                angle_rows = [
                    v
                    for v in csv.DictReader((old / "release/angles.csv").open())
                    if v["mode"] == "revised"
                    and v["input"] == "False"
                    and v["tag"] == t
                ]
                assert len(angle_rows) == 12
                avg["normal"] = None
            else:
                local = []
                for i, ((k, R), (_, truth), (_, cand)) in enumerate(
                    zip(cameras(), samples(gt), samples(m))
                ):
                    s = score(truth, cand)
                    mae = None
                    if t not in tests:
                        with np.load(old / extra.get(t, t) / (k + ".npz")) as data:
                            rgb = data["rgb"].astype(float)
                            z = data["z"]
                        depth, out = raster(
                            m.vertices @ R.T * 96,
                            m.faces,
                            m.colors[:, :3].astype(float),
                            192,
                        )
                        from scipy.ndimage import binary_erosion

                        ok = binary_erosion(
                            np.isfinite(z) & np.isfinite(depth), iterations=2
                        )
                        mae = abs(rgb[ok] - out[ok]).mean()
                    local.append(
                        dict(
                            tag=t,
                            mode=mode,
                            view=k,
                            depth=s["depth_mae"],
                            iou=s["iou"],
                            normal=s["normal_deg"],
                            mae=mae,
                        )
                    )
                details.extend(local)
                avg = {
                    k: np.mean([a[k] for a in local[5:]])
                    if local[0][k] is not None
                    else None
                    for k in ["depth", "iou", "mae", "normal"]
                }
            rows.append(
                dict(
                    tag=t,
                    mode=mode,
                    changed=not same,
                    method=info.get("method", "none"),
                    parts=parts,
                    holes=holes,
                    **stats,
                    **avg,
                )
            )
        print(
            t, same, [(r["depth"], r["iou"], r["mae"]) for r in rows[-2:]], flush=True
        )
        save(dst / "summary.csv", rows)
        save(dst / "angles.csv", details)
    for part in [rows[:20], rows[20:32], rows[:32], rows[32:], rows]:
        print(
            len(part) // 2,
            np.array([[r[k] for k in ["depth", "iou"]] for r in part])
            .reshape(-1, 2, 2)
            .mean(0),
        )


if __name__ == "__main__":
    report()
