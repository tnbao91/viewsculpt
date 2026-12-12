"""Run the packaged reconstruction using cached prediction tensors only."""

import sys

from edge49_batch import install
from edge49_case import images as old
from rim50_run import images, root

import viewsculpt

install()
assert "/rim50/final/isolate/" in viewsculpt.__file__
for t in sys.argv[1:]:
    print(t, flush=True)
    files = old(t) if t == "console" else images(t)
    result = viewsculpt.reconstruct(files, size=192, fusion="clay", aligned=True)
    result.save(root / "release" / f"{t}.glb")
    print(result.report.get("recess"), flush=True)
