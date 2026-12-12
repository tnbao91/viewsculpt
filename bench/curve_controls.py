import json

import numpy as np
from curve_adjust import select
from curve_detect import groups, proposals
from curve_fit import prepare_data
from curve_search import search
from examples import knight_sheet
from model_audit import DIR, OUT, ROOT, names, photo, tags

from viewsculpt import Mesh, prepare


def run():
    data = {}
    for tag in [*tags, "knight"]:
        if tag == "otter":
            src = Mesh.load(ROOT / "audit/parts/cli/reduced.glb")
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
        center, conf, clusters = groups(views[0])
        traces = list(proposals(src, views))
        print(tag, round(conf, 3), len(traces), flush=True)
        values = []
        if traces:
            inputs = prepare_data(src, views)
            for c, p in traces:
                row = search(c, p, inputs)
                print(np.round(row["scores"], 1), flush=True)
                values.append(row)
        data[tag] = select(values, inputs) if values else []
        print("Accepted", tag, len(data[tag]), flush=True)
        (ROOT / "audit/lines/selected.json").write_text(json.dumps(data, indent=2))


if __name__ == "__main__":
    run()
