import sys
from shutil import copyfile

from basin_audit import compare, draw
from meridian_cases import Mesh, out, root, shape, viewsculpt
from meridian_check import case
from shell_frames import build

from viewsculpt import basin


def evaluate(tag):
    o = shape(tag)
    m = Mesh.load(out / f"{tag}-before.glb")
    b = Mesh.load(out / f"{tag}.glb")
    original = (
        Mesh.load(out.parent / f"{tag}-raw.glb") if tag in ("curve", "flared") else m
    )
    return compare(tag, o, m, b, out, original)


if __name__ == "__main__":
    assert "/meridian/final/isolate/" in viewsculpt.__file__
    if sys.argv[1] == "draw":
        draw(sys.argv[2:], evaluate, out, "Audit.35", "Audit.36")
    else:
        for t in sys.argv[1:]:
            if t not in ("curve", "flared"):
                if t == "flatbase":
                    copyfile(
                        root.parent / "shell/release/flatbase.glb",
                        out / "flatbase-before.glb",
                    )
                _, m, vs = case(t)
                try:
                    b, info = basin.solve(m, vs)
                except ValueError as exc:
                    b = m
                    info = dict(selected=False, reason=str(exc))
                viewsculpt.Result(
                    b, dict(basin=info, stage="replay on unmodified audit.35 proposal")
                ).save(out / f"{t}.glb")
            build(t, evaluate, out)
