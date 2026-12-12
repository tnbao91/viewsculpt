"""Compare exported geometry to audit.30, checking orientation against the fixed input mesh."""

import sys

import hidden_gallery as gallery
import hidden_review as audit
import inner_frames as frames
import inner_normals as normals
import inner_report as report
from fair_build import Mesh, dst, prior, ref, source

import viewsculpt

previous = dst
if "/sections/final/isolate/" in viewsculpt.__file__:
    dst = dst.parents[1] / "sections/release"
if "/band/final/isolate/" in viewsculpt.__file__:
    dst = dst.parents[1] / "band/release"
for mod in (audit, gallery, frames, normals):
    mod.target = ref
    mod.dst = dst
    mod.baseline = prior
report.dst = dst


def check(t):
    rows, views = audit.compare(t, Mesh.load(source(t)))
    audit.save(rows, f"{t}-distance.csv")
    audit.save(views, f"{t}-views.csv")
    audit.save([normals.run(t)], f"{t}-normals.csv")
    gallery.chart(t)


if __name__ == "__main__":
    cmd = sys.argv[1]
    tags = sys.argv[2:]
    if cmd == "combine":
        import csv

        report.combine(tags)
        rows = []
        for tag in tags:
            with (dst / f"{tag}-normals.csv").open() as f:
                rows.extend(csv.DictReader(f))
        audit.save(rows, "normals.csv")
        report.render_comparison(["ridge", "wide", "staggered", "boot"])
    else:
        for tag in tags:
            if cmd == "reuse":
                import shutil

                import numpy as np

                a, b = [Mesh.load(p / f"{tag}.glb") for p in (previous, dst)]
                np.testing.assert_array_equal(a.vertices, b.vertices)
                np.testing.assert_array_equal(a.faces, b.faces)
                for suffix in [
                    ".png",
                    "-0.webp",
                    "-1.webp",
                    "-2.webp",
                    "-distance.csv",
                    "-views.csv",
                    "-normals.csv",
                ]:
                    shutil.copy2(previous / (tag + suffix), dst / (tag + suffix))
                print(tag, "unchanged geometry", flush=True)
            elif cmd == "frames":
                frames.build(tag)
            else:
                check(tag)
