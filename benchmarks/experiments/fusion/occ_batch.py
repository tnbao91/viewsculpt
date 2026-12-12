"""Rebuild and validate the installed candidate, including GLB round-trip."""

import csv
import sys

import numpy as np
from body_build import verify
from filter_trial import review
from fixtures import OUT
from research_geometry import reconstruct
from topo_probe import dest, inputs, root
from transfer_review import samples

import viewsculpt
from audit import plot
from viewsculpt import Mesh

tags = "bunny closed cow bone loop panel otter seal".split()
out = dest.parent / "occlusion" / "release"
out.mkdir(exist_ok=True)


def compare():
    with (out / "results.csv").open("w") as stream:
        w = csv.writer(stream)
        w.writerow(
            "tag version euler faces pairs meshlab iou depth normal detail_corr detail_mae".split()
        )
        for tag in tags:
            p = root / tag
            scan = (p / "reference.glb").exists()
            ref = Mesh.load(p / "reference.glb" if scan else OUT / tag / "truth.glb")
            refs = dict(samples(ref))
            models = {"Reference": ref}
            for ver, path in [
                ("audit.3", dest / "release" / (tag + ".glb")),
                ("audit.4", out / (tag + ".glb")),
            ]:
                m = Mesh.load(path)
                s = verify(m, None)
                vals = review(m, refs)
                print(tag, ver, s, np.round(vals, 5), flush=True)
                w.writerow(
                    [
                        tag,
                        ver,
                        s["euler"],
                        s["faces"],
                        s["pairs"],
                        s["meshlab_faces"],
                        *vals,
                    ]
                )
                models[ver] = m
            plot(f"occlusion/release/{tag}.png", models, [-45, 37, 125], True)


if __name__ == "__main__":
    if sys.argv[1] == "compare":
        compare()
    else:
        print(viewsculpt.__file__, flush=True)
        assert "/isolate/" in viewsculpt.__file__
        for tag in sys.argv[1:]:
            r = reconstruct(inputs(tag), size=192, aligned=True, fusion="clay")
            print(r.save(out / (tag + ".glb")), r.report["comparison"], flush=True)
