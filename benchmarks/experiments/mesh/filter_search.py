import json

import numpy as np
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
    c, p = list(more(src, v, params, initial))[5]
    rows = []
    for center in [initial[0]["center"], c + 0.5, c + 1]:
        for seed in [31, 77, 164]:
            row = search(center, p, data, seed)
            print(
                round(center, 2),
                seed,
                np.round(row["scores"], 1),
                round(row["radius"], 2),
                flush=True,
            )
            rows.append(row)
    (dest / "retry.json").write_text(json.dumps(rows, indent=2))
