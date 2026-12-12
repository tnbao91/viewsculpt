import os

import numpy as np
from fixtures import OUT, N

from viewsculpt.coreml import predict
from viewsculpt.images import prepare

for tag in ("seal", "loop", "otter"):
    for angle in ("front", "left", "back"):
        v = prepare({"front": OUT / tag / (angle + ".png")}, N, aligned=True)[0]
        predict(v, os.environ["VIEWSCULPT_MODEL"])
        print(tag, angle, np.percentile(v.depth[v.mask], [2, 50, 98]), flush=True)
