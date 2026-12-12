"""Build a matched batch from the same input tensors used for both releases."""

import runpy
import sys

import edge49_batch
import edge49_case
from rim50_cases import names, root

import viewsculpt


def images(tag):
    return {k: root / tag / f"{k}.png" for k in names}


if __name__ == "__main__":
    mode = sys.argv.pop(1)
    if mode == "cache":
        edge49_case.images = images
        runpy.run_module("edge49_batch", run_name="__main__")
    else:
        edge49_batch.install()
        print(viewsculpt.__file__, flush=True)
        for t in sys.argv[1:]:
            print(t, flush=True)
            m = viewsculpt.reconstruct(images(t), size=192, fusion="clay", aligned=True)
            m.save(root / t / f"{mode}.glb")
            print(m.report.get("contour"), flush=True)
