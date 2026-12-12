import json

import numpy as np
from body_build import verify
from edge_select import loss
from part_build import join
from relief_probe import dest, inputs

for file in sorted(dest.glob("*/*/peaks.json")):
    mode, tag = file.parts[-3:-1]
    m, v, lighting = inputs(tag, mode, "candidate")
    base = loss(m, v, lighting)
    for p in json.loads(file.read_text()):
        p = np.array(p)
        try:
            q = join(m, [p], 192)
            verify(q, None)
            gain = base - loss(q, v, lighting)
            print(
                mode,
                tag,
                p[:2].round(1),
                gain.round(1),
                round(gain.sum(), 1),
                flush=True,
            )
        except ValueError as err:
            print(mode, tag, str(err)[:75])
