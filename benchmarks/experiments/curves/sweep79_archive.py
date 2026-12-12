import csv
from pathlib import Path

from sweep79_check import c, old, root

from viewsculpt import Mesh, prepare
from viewsculpt.crossbar import detect
from viewsculpt.filament import finish
from viewsculpt.rim_depth import frames

with (root / "release/archive.csv").open("w") as f:
    w = csv.writer(f)
    w.writerow(["path", "candidate", "selected", "method"])
    mapping = {
        str(Path(r["model"]).parent): Path(r["model"])
        for r in csv.DictReader((old / "release/archive.csv").open())
    }
    for r in csv.DictReader((old / "release/screen.csv").open()):
        p = Path(r["path"])
        vs = prepare(
            {k: p / (k + ".png") for k in c.names}, int(r["resolution"]), aligned=True
        )
        cand = any(True for b in frames(vs))
        if not cand:
            v = {q.name: q for q in vs}
            try:
                detect(v["front"], v["left"], v["top"])
            except ValueError:
                pass
            else:
                cand = True
        if not cand or str(p) not in mapping:
            w.writerow([p, cand, "", ""])
            continue
        m = Mesh.load(mapping[str(p)])
        q, info = finish(m, vs)
        print(p, info, flush=True)
        w.writerow([p, cand, info["selected"], info.get("method", info.get("reason"))])
