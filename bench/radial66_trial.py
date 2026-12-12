import shutil
from pathlib import Path

import cross65_cases as old
import general57_score as score
import light64_materials as mat
from axis62_run import size

from viewsculpt import prepare
from viewsculpt.contour import project
from viewsculpt.revolution import build, profile

root = Path("audit/radial66")
if __name__ == "__main__":
    score.root = root
    for t in mat.tags + old.known + list(old.cases):
        special = t in mat.tags
        vs = prepare(
            mat.images(t) if special else old.images(t),
            192 if special else size(t),
            aligned=True,
        )
        data = profile(vs)
        if data is None:
            continue
        info = []
        m = build(data, info)
        print(t, info, flush=True)
        d = root / t
        d.mkdir(exist_ok=True)
        src = Path("audit/cross65/finish" if special else "audit/cross65/cases") / t
        for suffix in [".glb", "-score.csv"]:
            shutil.copy(
                src / (("standard" if special else "final") + suffix),
                d / ("standard" + suffix),
            )
        shutil.copy(src / "truth.glb", d / "truth.glb")
        for mode in ["raw", "fit"]:
            if mode == "fit":
                m = project(m, vs, steps=6, passes=6)
            m.save(d / (mode + ".glb"))
            score.audit(t, mode)
    print("screened", len(mat.tags) + len(old.known) + len(old.cases))
