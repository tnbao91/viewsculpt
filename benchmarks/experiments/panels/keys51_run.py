"""Run package from five registered clay PNGs. Shared predictions across versions."""

import runpy
import sys
from pathlib import Path

import edge49_batch
import edge49_case
from model_audit import names

import viewsculpt

root = Path(__file__).resolve().parents[3] / "audit/keys51"
dst = root / "release"
old = [
    "pad",
    "keys",
    "mixed",
    "switches",
    "thin",
    "surface",
    "radio",
    "deep",
    "shallow",
]


def folder(t):
    return root.parent / "plane" / t if t in old else root / t


def images(t):
    return {k: folder(t) / f"{k}.png" for k in names}


def truth(t):
    return viewsculpt.Mesh.load(folder(t) / "target.glb")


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
            result = viewsculpt.reconstruct(
                images(t), size=192, aligned=True, fusion="clay"
            )
            result.save(dst / (t + ("-before" if mode == "old" else "") + ".glb"))
            print(result.report.get("keybed", result.report.get("recess")), flush=True)
