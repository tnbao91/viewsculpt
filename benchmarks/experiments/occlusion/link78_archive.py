import csv
from pathlib import Path

from link78_score import Mesh, dst, np, samples, score, topology

from viewsculpt import prepare
from viewsculpt.filament import finish

with (dst / "archive.csv").open("w") as f:
    w = csv.writer(f)
    w.writerow(["model", "parts", "selected", "reason"])
    for r in csv.DictReader((dst / "screen.csv").open()):
        p = Path(r["path"])
        path = next(
            (
                p / k
                for k in ("revised.glb", "final.glb", "standard.glb", "adaptive.glb")
                if (p / k).exists()
            ),
            None,
        )
        if not path:
            continue
        m = Mesh.load(path)
        try:
            parts, h = topology(m.vertices, m.faces)
        except ValueError:
            w.writerow([path, "invalid", False, "open or inverted"])
            continue
        if parts != 2 and r["proposed"] != "True":
            w.writerow([path, parts, False, "filtered"])
            continue
        vs = prepare(
            {k: p / (k + ".png") for k in ["front", "left", "back", "right", "top"]},
            int(r["resolution"]),
            aligned=True,
        )
        candidate, info = finish(m, vs)
        w.writerow(
            [path, parts, info["selected"], info.get("reason", info.get("method"))]
        )
        if info["selected"]:
            print(path, info, flush=True)
            if (p / "truth.glb").exists():
                for q in [m, candidate]:
                    ss = [
                        score(a, b)
                        for (_, a), (_, b) in zip(
                            samples(Mesh.load(p / "truth.glb")), samples(q)
                        )
                    ][5:]
                    print(
                        [
                            float(np.mean([s[k] for s in ss]))
                            for k in ["depth_mae", "iou", "normal_deg"]
                        ],
                        flush=True,
                    )
