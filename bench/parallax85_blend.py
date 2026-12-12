import runpy
from pathlib import Path

import numpy as np
from scipy import ndimage as nd

from viewsculpt import elliptic

original = elliptic.round_slices


def blend(field):
    count = original(field)
    if count:
        np.clip(field, -3, 3, out=field)
        nd.gaussian_filter(field, (0.58, 1.28, 0.58), output=field)
    return count


if __name__ == "__main__":
    elliptic.round_slices = blend
    runpy.run_path(
        str(Path(__file__).with_name("parallax85_external.py")), run_name="__main__"
    )
