import sys
from pathlib import Path

from model_audit import names
from under_build import process
from under_eval import cases, dest, inputs, transfer

from viewsculpt import prepare


def run(folder, tags):
    for tag in tags:
        if tag in cases:
            _, views = inputs(tag)
            src = transfer / "verified" / ("otter-exposure" if tag == "otter" else tag)
        else:
            source = dest / "holdout" / tag
            src = source / "baseline"
            views = prepare(
                {k: source / (k + ".png") for k in names}, 192, aligned=True
            )
        print(tag, flush=True)
        process(src / "candidate.glb", views, folder / tag)


if __name__ == "__main__":
    run(Path(sys.argv[1]), sys.argv[2:] or cases)
