import json
import shutil
import sys
from pathlib import Path

import numpy as np
import planes73_cases as data
from arms72_data import bar
from planes73_cases import box, c, render, tm

root = Path("audit/sections75")
data.root = c.root = root
original = json.loads((root.parent / "planes73/release/tags.json").read_text())
fresh = ["Tower", "Teeth", "Short", "Wheel", "Dial", "Cut", "Stripe", "Shift"]


def build():
    for t in original:
        q = root / t
        q.mkdir(exist_ok=True)
        for name in [k + ".png" for k in c.names] + [
            "truth.glb",
            "revised.glb",
            "revised-score.csv",
        ]:
            shutil.copyfile(
                root.parent / "planes73" / t / name,
                q / name.replace("revised", "standard"),
            )
    base = box([124, 24, 68], [0, -40, 0])

    def union(*args):
        return tm.boolean.union(args, engine="manifold")

    arms = [box([16, 84, 34], [i, 10, 5]) for i in [-44, 0, 44]]
    wheel = tm.creation.cylinder(radius=37, height=48, sections=56).apply_translation(
        [9, -12, 4]
    )
    objects = [
        union(base, box([80, 32, 50], [4, -14, 3]), box([36, 48, 30], [12, 24, -3])),
        union(base, *arms),
        union(base, arms[0], arms[2], box([16, 84, 10], [0, 10, 5])),
        wheel,
        union(wheel, bar([9, 17, 1], [9, 78, 1], 4)),
        tm.boolean.difference(
            [base, box([30, 16, 84], [0, -30, 0])], engine="manifold"
        ),
        union(base, *arms),
        union(base, box([16, 84, 26], [-44, 10, -17]), box([16, 84, 26], [44, 10, 17])),
    ]
    for t, m in zip(fresh, objects):
        render(t, m, light=(0.46, 0.55, 0.69), tint=(122, 186, 172))
    from PIL import Image

    p = root / "Stripe/front.png"
    a = np.array(Image.open(p))
    a[126:140, 52:126, :3] = [214, 69, 76]
    Image.fromarray(a).save(p)
    assert all(
        (root / "Teeth" / (k + ".png")).read_bytes()
        == (root / "Short" / (k + ".png")).read_bytes()
        for k in c.names
    )


def run(mode):
    for t in fresh:
        p = root / t
        r = c.viewsculpt.reconstruct(c.images(t), aligned=True, size=192, model=None)
        r.save(p / (mode + ".glb"))
        print(t, r.report.get("sections"), flush=True)
        c.score.root = root
        c.score.audit(t, mode)


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "build":
        build()
    elif mode == "old":
        c.run("revised", original)
    else:
        run(mode)
