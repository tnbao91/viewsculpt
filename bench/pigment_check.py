import sys

import numpy as np
from groove_cases import painted
from pigment_cases import images, photo, shape

from viewsculpt import prepare
from viewsculpt.pigment import separate

for tag in sys.argv[1:]:
    ref = shape(tag)
    views = (
        painted(ref) if tag == "paint" else prepare(images(ref, tag), 192, aligned=True)
    )
    result, s = separate(views)
    print(tag, s)
    for v, o in zip(views, result, strict=True):
        gt = np.asarray(photo(*ref.render(v.name, 192)))[:, :, :3].astype(float)
        m = v.mask & (abs(gt - v.rgb).max(2) > 5)
        if m.any():
            print(
                v.name,
                m.sum(),
                *[round(abs(gt[m] - a.rgb[m]).mean(), 2) for a in (v, o)],
            )
