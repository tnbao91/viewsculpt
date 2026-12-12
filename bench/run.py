import os

from evaluate import run
from fixtures import generate
from holdout import generate_shell
from unseen import create, measure

if __name__ == "__main__":
    if not os.getenv("VIEWSCULPT_MODEL"):
        raise SystemExit(
            "Set VIEWSCULPT_MODEL to a MoGe mlpackage for the AI benchmark."
        )
    for tag in ["bowl", "seal", "loop", "otter", "panel"]:
        if tag == "bowl":
            generate_shell()
        elif tag == "panel":
            create()
        else:
            generate(tag)
        run(tag, "base", ["front"], steps=0, model=None)
        run(tag, "cpu", ["front"], model=None)
        run(tag, "one", ["front"])
        run(tag, "three", ["front", "left", "back"])
        if tag == "panel":
            measure()
