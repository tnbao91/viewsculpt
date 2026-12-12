import sys
from pathlib import Path

import material71_cases as c
from material71_blind import blind

import viewsculpt

root = Path("audit/albedo77")
tags = [s + "-base" for s in c.objects] + blind
dst = root / "release"


def run(group, mode):
    c.edge49_batch.install()
    print(viewsculpt.__file__, flush=True)
    for t in group:
        p = root / t
        p.mkdir(exist_ok=True)
        r = viewsculpt.reconstruct(
            c.images(t),
            aligned=True,
            size=192,
            color=True,
            **({"estimate_albedo": True} if mode == "revised" else {}),
        )
        r.save(p / (mode + ".glb"), unlit=mode == "standard")
        print(t, len(r.mesh.faces), r.report.get("albedo"), flush=True)


if __name__ == "__main__":
    run(tags, sys.argv[1])
