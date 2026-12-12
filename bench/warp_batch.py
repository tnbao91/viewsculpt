import sys

from lamp import policy
from relief_review import cases
from relief_run import dest, folder, names
from warp_build import process, read

from viewsculpt import prepare

out = dest.parent / "warp/verified"


def source(case):
    base, src = folder(*case.split("/"))
    rel = dest / "final" / case
    if case == "drift/otter":
        src = dest.parent / "filter/final"
        rel = src / "relief"
    path = (
        rel / "relief.glb"
        if read(rel / "decision.json")["status"] == "accepted"
        else src / "candidate.glb"
    )
    return base, src, rel, path


if __name__ == "__main__":
    tv = "--tv" in sys.argv
    if tv:
        out = out.parent / "regular"
    for case in cases[int(sys.argv[1]) :: int(sys.argv[2])]:
        base, src, rel, path = source(case)
        record = read(src / "run.json")
        info = record["lighting"]
        views = prepare({k: base / (k + ".png") for k in names}, 192, aligned=True)
        with policy(info["separate"], info.get("world_axis")):
            process(
                path, views, src, out / case, record["source_euler"], rel, curvature=tv
            )
