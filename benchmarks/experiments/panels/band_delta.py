"""Independent paired sampling. Intervals quantify Monte Carlo uncertainty only."""

import csv

import numpy as np
from fair_build import Mesh, prior, ref, root
from hidden_score import distances, probes

dst = root.parent / "band/release"
out = []
for path in sorted(dst.glob("*.glb")):
    tag = path.stem
    p, s = probes(ref(tag), 72451, 120000)
    p = p[~s]
    d30, d32, d33 = [
        distances(Mesh.load(m), p)
        for m in [prior(tag), root.parent / "sections/release" / path.name, path]
    ]
    row = dict(tag=tag, n=len(p), a30=d30.mean(), a32=d32.mean(), a33=d33.mean())
    for version, before in [("30", d30), ("32", d32)]:
        diff = d33 - before
        delta = diff.mean()
        margin = 1.96 * diff.std(ddof=1) / np.sqrt(len(p))
        row.update(
            {
                f"delta_{version}": delta,
                f"margin_{version}": margin,
                f"better_{version}": bool(delta + margin < 0),
                f"worse_{version}": bool(delta - margin > 0),
            }
        )
    out.append(row)
    print(
        tag,
        *np.round(
            [row[k] for k in ["delta_30", "margin_30", "delta_32", "margin_32"]], 6
        ),
        flush=True,
    )
assert len(out) == 15
with (dst / "paired.csv").open("w") as fp:
    w = csv.DictWriter(fp, fieldnames=out[0])
    w.writeheader()
    w.writerows(out)
for key in ["better_30", "worse_30", "better_32", "worse_32"]:
    print(key, sum(r[key] for r in out))
