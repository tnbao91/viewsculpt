"""Fixed input protocol for paired reconstruction and output inspection."""

import json
import sys
from pathlib import Path

import edge49_batch
from keys51_run import dst as previous
from keys51_run import images as archived
from keys51_run import names
from keys51_run import truth as old_truth

import viewsculpt
from viewsculpt import Mesh

root = Path(__file__).resolve().parents[3] / "audit/caps52"
dst = root / "release"
extra = ["loft", "short", "tall", "deck"]


def images(t):
    return {k: root / t / f"{k}.png" for k in names} if t in extra else archived(t)


def truth(t):
    return Mesh.load(root / t / "target.glb") if t in extra else old_truth(t)


def read(t):
    return (
        Mesh.load(previous / f"{t}.glb"),
        viewsculpt.prepare(images(t), 192, aligned=True),
        json.loads((previous / f"{t}.json").read_text())["keybed"],
    )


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
        print(result.report.get("caps"), flush=True)
