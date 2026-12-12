import json

import numpy as np
from body_build import verify
from edge_select import loss
from relief_build import diagnose
from relief_extra import extra
from relief_patch import compose
from relief_probe import dest, inputs
from scipy import ndimage as nd

for mode in ["world", "drift"]:
    m, v, lighting = inputs("hare", mode, "candidate")
    data = json.loads((dest / "verified" / mode / "hare/decision.json").read_text())[
        "attempts"
    ][0]
    h = np.array(data["shell"])
    parts = list(np.array(data["parts"]))
    q = extra(h, parts, v, lighting)
    if q is not None:
        parts.append(q)
    for reach in [0.68, 0.78, 0.86, 0.94]:
        try:
            out = compose(
                m, h, parts, [], margin=0.8, reach=0.6, clear=True, protect=reach
            )
            verify(out, None)
            gain = loss(m, v, lighting) - loss(out, v, lighting)
            print(
                mode,
                reach,
                gain.round(1),
                gain.sum().round(1),
                diagnose(out, v, lighting, h),
                flush=True,
            )
            if reach == 0.6:
                for view in v:
                    z, p = out.render(view.name, 192)
                    pred = np.maximum(*[p @ g[:3] + g[3] for g in lighting[view.name]])
                    dif = abs(pred - view.rgb.mean(2))
                    labels, n = nd.label(
                        (dif > 25) & np.isfinite(z) & nd.binary_erosion(view.mask),
                        np.ones((3, 3)),
                    )
                    print(
                        view.name,
                        [
                            (
                                int((labels == i).sum()),
                                np.round(nd.center_of_mass(labels == i), 1).tolist(),
                            )
                            for i in np.argsort(np.bincount(labels.ravel()))[:-5:-1]
                            if i
                        ],
                    )
        except ValueError as e:
            print(str(e)[:65])
