"""Fixed input protocol for paired reconstruction and output inspection."""

import sys
from pathlib import Path

import edge49_batch
from caps52_run import images as archived
from caps52_run import names
from caps52_run import truth as old_truth

import viewsculpt
from viewsculpt import Mesh

root = Path(__file__).resolve().parents[1] / "audit/fillet53"
dst = root / "release"
previous = root.parent / "caps52" / "release"
extra = "tray shallow bin frame tile channel angle-loft angle-short angle-tall angle-deck dock plate side locker".split()


def images(t):
    return {k: root / t / f"{k}.png" for k in names} if t in extra else archived(t)


def truth(t):
    return Mesh.load(root / t / "target.glb") if t in extra else old_truth(t)


if __name__ == "__main__":
    mode = sys.argv.pop(1)
    if mode == "cache":
        import runpy

        import edge49_case

        edge49_case.images = images
        runpy.run_module("edge49_batch", run_name="__main__")
        sys.exit()
    edge49_batch.install()
    print(viewsculpt.__file__, flush=True)
    for t in sys.argv[1:]:
        print(t, flush=True)
        result = viewsculpt.reconstruct(
            images(t), size=192, aligned=True, fusion="clay"
        )
        result.save(dst / (t + ("-before" if mode == "old" else "") + ".glb"))
        print(result.report.get("fillet"), flush=True)
