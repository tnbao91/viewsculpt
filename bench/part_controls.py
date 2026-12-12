import json

import numpy as np
from examples import knight_sheet
from inverse import calibrate
from model_audit import DIR, OUT, ROOT, names, photo, tags
from part_build import infer
from part_fit import parts

from viewsculpt import Mesh, prepare


def run():
    data = {}
    for tag in [*tags, "knight"]:
        if tag == "otter":
            src = Mesh.load(ROOT / "audit/inverse/cli/trial-3.glb")
            images = {k: OUT / tag / f"{k}.png" for k in names}
        elif tag == "knight":
            src = Mesh.load(ROOT / "audit/lod/verified/knight-80000.glb")
            images = knight_sheet()
        else:
            src = Mesh.load(ROOT / f"audit/inverse/{tag}-five.glb")
            gt = Mesh.load(
                DIR / "pot-truth.glb" if tag == "pot" else OUT / tag / "truth.glb"
            )
            images = {k: photo(*gt.render(k, 192)) for k in names}
        views = prepare(images, 192, aligned=True)
        light = calibrate(src, views, True)[0][-2:]
        raw = parts(views[0], light)
        kept = infer(src, views)
        data[tag] = dict(raw=np.array(raw).tolist(), kept=np.array(kept).tolist())
        print(tag, len(raw), len(kept), np.array(kept).round(2), flush=True)
    (ROOT / "audit/parts/controls.json").write_text(json.dumps(data, indent=2))


if __name__ == "__main__":
    run()
