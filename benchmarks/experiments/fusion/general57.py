"""Default five-view reconstruction versus unseen views of archived objects."""

import runpy
import sys
from pathlib import Path

import edge49_batch
from fixtures import OUT, photo
from model_audit import names
from research_geometry import reconstruct

from viewsculpt import Mesh

root = Path("audit/general57")
dev = "bunny cow scan otter bowl seal loop panel spot armadillo horse-up rocker-arm".split()
later = "beast bimba fandisk igea max-planck nefertiti stanford-bunny".split()
tags = dev + later


def ref(t):
    if t in ["bunny", "cow", "scan"]:
        return Mesh.load(Path("audit/organic") / t / "reference.glb")
    if (OUT / t / "truth.glb").exists():
        return Mesh.load(OUT / t / "truth.glb")
    from freeform import reference

    return reference(t)


def images(t):
    return {k: root / t / f"{k}.png" for k in names}


if __name__ == "__main__":
    mode = sys.argv.pop(1)
    if mode == "build":
        for t in tags:
            (root / t).mkdir(exist_ok=True)
            m = ref(t)
            m.save(root / t / "truth.glb")
            for k, p in images(t).items():
                photo(*m.render(k, 192)).save(p)
    elif mode == "cache":
        import edge49_case

        edge49_case.images = images
        sys.argv.extend(tags)
        runpy.run_module("edge49_batch", run_name="__main__")
    else:
        edge49_batch.install()
        for t in tags[int(sys.argv[1]) :: 4]:
            print(t, mode, flush=True)
            try:
                r = reconstruct(images(t), size=192, aligned=True, fusion=mode)
                r.save(root / t / f"{mode}.glb")
            except ValueError as e:
                print(t, e, flush=True)
