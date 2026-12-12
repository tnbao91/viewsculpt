import json
import sys

from lamp import policy
from relief_build import process
from relief_probe import dest, names, root

from viewsculpt import prepare


def folder(mode, tag):
    base = (dest if mode == "fresh" else root) / mode / tag
    return base, base / ("rotated" if mode == "world" else "auto")


def run(label, mode, tag):
    base, source = folder(mode, tag)
    info = json.loads((source / "run.json").read_text())["lighting"]
    views = prepare({k: base / (k + ".png") for k in names}, 192, aligned=True)
    out = dest / label / mode / tag
    print(mode, tag, flush=True)
    with policy(info["separate"], info.get("world_axis")):
        process(
            source / "candidate.glb", views, out, source / "features/parts/parts.json"
        )
    print(json.loads((out / "decision.json").read_text())["attempts"], flush=True)


if __name__ == "__main__":
    for spec in sys.argv[2:]:
        run(sys.argv[1], *spec.split("/"))
