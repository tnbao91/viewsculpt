import json
import time

import numpy as np
from fixtures import OUT, ROOT, photo
from PIL import Image
from research_geometry import reconstruct

from viewsculpt import Mesh, prepare


def knight_sheet():
    # Dataset adapter only: split the supplied three-view sheet into square canvases.
    src = Image.open(ROOT / "tests/fixtures/knight/input.webp").convert("RGB")
    sheet = {}
    for name, x, left_edge, r in [
        ("front", 405, 0, 760),
        ("left", 955, 760, 1160),
        ("back", 1515, 1160, 1920),
    ]:
        im = Image.new("RGB", (1024, 1024), src.getpixel((0, 0)))
        im.paste(src.crop((left_edge, 28, r, 1052)), (512 + left_edge - x, 0))
        sheet[name] = im
    return sheet


def examples():
    sheet = knight_sheet()
    for key, source, aligned, color in [
        ("knight", sheet, True, False),
        (
            "color",
            ROOT / "tests/fixtures/portrait/input.png",
            False,
            True,
        ),
    ]:
        if key == "color" and not source.exists():
            continue
        size = 320
        v = prepare(source, size, aligned=aligned)
        start = time.perf_counter()
        r = reconstruct(
            v,
            size=size,
            aligned=aligned,
            color=color,
            steps=6,
            detail=0.18 if color else 1.0,
        )
        path = r.save(OUT / (key + ".glb"))
        model = Mesh.load(path)
        report = {"seconds": time.perf_counter() - start, "views": {}}
        for view in v:
            z, p = model.render(view.name, size)
            m = np.isfinite(z)
            report["views"][view.name] = float(
                (m & view.mask).sum() / (m | view.mask).sum()
            )
        print(key, report, flush=True)
        (OUT / (key + "-check.json")).write_text(json.dumps(report, indent=2))
        for angle in ["front", 37, "left", "back"]:
            photo(*model.render(angle, size)).save(OUT / f"{key}-{angle}.png")


if __name__ == "__main__":
    examples()
