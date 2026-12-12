"""Regenerate the original eight GLBs from the candidate installed in isolation."""

import sys

from research_geometry import reconstruct
from topo_probe import inputs, root
from track_cases import dest as out

import viewsculpt
from viewsculpt.branches import proposal

if __name__ == "__main__":
    print(viewsculpt.__file__, flush=True)
    assert "/tracks/isolate/" in viewsculpt.__file__
    for tag in sys.argv[1:]:
        vs = inputs(tag)
        res = reconstruct(vs, size=192, aligned=True, fusion="clay")
        p = res.save(out / (tag + ".glb"))
        print(
            tag,
            proposal(vs),
            res.report["initialization"],
            p.read_bytes() == (root.parent / "sweep/release" / p.name).read_bytes(),
            flush=True,
        )
