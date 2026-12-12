"""Additional inputs defined after building the .67 package."""

import runpy
import sys

from vessel67_cases import build, edge49_case, images

blind = {
    "fresh-long": (148, 22, 39, 6, 131, 88, (0.41, -0.63, 0.59)),
    "fresh-long-rings": (148, 22, 39, 6, 131, 88, (0.41, -0.63, 0.59)),
    "fresh-low": (132, 27, 37, 4, 42, 120, (-0.59, 0.32, 0.68)),
    "fresh-low-rings": (132, 27, 37, 4, 42, 120, (-0.59, 0.32, 0.68)),
    "flat-fresh": (150, 20, 35, 5, 77, 112, (-0.39, -0.43, 0.8)),
    "fresh-solid": (136, 24, 34, 3, 0, 72, (0.67, 0.14, 0.68)),
}
if __name__ == "__main__":
    for t, p in blind.items():
        build(t, p)
    edge49_case.images = images
    sys.argv[1:] = blind.keys()
    runpy.run_module("edge49_batch", run_name="__main__")
