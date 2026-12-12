import json

import numpy as np
from curve_adjust import select
from curve_fit import prepare_data
from curve_search import search
from filter_probe import root as dest
from filter_seed import more
from lamp import policy
from relief_probe import inputs, root

from viewsculpt import Mesh

if __name__ == "__main__":
    folder = root / "drift/otter/auto/features"
    _, v, _ = inputs("otter", "drift", "candidate")
    src = Mesh.load(folder / "parts/full.glb")
    params = json.loads((folder / "parts/parts.json").read_text())["parts"]
    initial = json.loads((folder / "lines/curves.json").read_text())["accepted"]
    with policy(True):
        data = prepare_data(src, v)
    rows = []
    for i, (c, p) in enumerate(more(src, v, params, initial)):
        print(i, round(c, 2), p.round(1), flush=True)
        row = search(c, p, data)
        print(
            "result",
            np.round(row["scores"], 2),
            "radius",
            round(row["radius"], 2),
            flush=True,
        )
        rows.append(row)
    accepted = select(rows, data)
    print("selected", len(accepted))
    (dest / "seeds.json").write_text(
        json.dumps(dict(initial=initial, rows=rows, accepted=accepted), indent=2)
    )
