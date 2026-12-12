import sys

from body_build import verify
from plane_build import process
from plane_controls import sets
from plane_probe import dest

from viewsculpt import Mesh

if __name__ == "__main__":
    for i, (case, path, views) in enumerate(sets()):
        if i % int(sys.argv[2]) != int(sys.argv[1]):
            continue
        process(
            path, views, dest / "final" / case, verify(Mesh.load(path), None)["euler"]
        )
