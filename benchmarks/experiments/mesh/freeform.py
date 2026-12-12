"""External geometry used exclusively for generating images and scoring exports."""

import sys

import numpy as np
import trimesh
from body_build import verify
from filter_trial import review
from fixtures import ROOT
from sweep_probe import inputs
from transfer_review import samples

import viewsculpt
from audit import plot
from viewsculpt import Mesh

root = ROOT / "audit/freeform"
tags = ["spot", "armadillo", "max-planck"]


def reference(tag):
    t = trimesh.load(
        root / "data" / f"{tag.removesuffix('-up')}.obj",
        force="mesh",
        skip_materials=True,
        merge_tex=True,
        merge_norm=True,
    )
    v = (t.vertices - t.bounds.mean(0)) * 1.66 / t.extents.max()
    print(tag, t.is_volume, t.euler_number, t.body_count, t.extents, flush=True)
    if tag == "horse-up":
        v = v[:, [0, 2, 1]] * [1, 1, -1]
    return Mesh(
        np.array(v) if tag == "igea" else np.array(v) * [-1, 1, -1], np.array(t.faces)
    )


if __name__ == "__main__":
    ver = sys.argv[1]
    for tag in sys.argv[2:] or tags:
        ref = reference(tag)
        if ver == "preview":
            plot(
                f"freeform/{tag}.png", {"ref": ref}, ["front", "left", "top", 37], False
            )
            continue
        assert f"/{ver}/isolate/" in viewsculpt.__file__
        vs = inputs(ref)
        try:
            r = viewsculpt.reconstruct(
                list(vs.values()), aligned=True, size=192, fusion="clay"
            )
            path = root / f"{ver}-{tag}.glb"
            r.save(path)
            obj = Mesh.load(path)
            print(
                tag,
                r.report["comparison"],
                verify(obj, None),
                review(obj, dict(samples(ref))),
                flush=True,
            )
            plot(
                f"freeform/{ver}-{tag}.png",
                {"Reference": ref, ver: obj},
                ["front", 37, 125, -45],
                True,
            )
        except ValueError as exc:
            print(tag, exc, flush=True)
