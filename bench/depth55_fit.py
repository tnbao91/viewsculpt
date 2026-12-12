"""Infer a recessed rectangular panel and one vertical divider from one shadowed view."""

import numpy as np
from depth55_cast import images, tags

from viewsculpt import prepare
from viewsculpt.shadow_depth import fit

if __name__ == "__main__":
    for t in tags:
        try:
            box, p, *rest = fit(prepare(images(t), 192, aligned=True))
            print(t, np.array(box), np.array(p), np.round(rest, 2))
        except Exception as e:
            print(t, e)
