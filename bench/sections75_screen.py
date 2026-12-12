import csv
from pathlib import Path

from PIL import Image

from viewsculpt import prepare
from viewsculpt.sections import proposal

paths = sorted(Path("audit").glob("*/*/front.png"))
with open("audit/sections75/release/screen.csv", "w") as fp:
    writer = csv.writer(fp)
    writer.writerow(["path", "resolution", "proposed", "reason"])
    for path in paths:
        if path.parts[1] in ("sections75", "planes73"):
            continue
        images = {
            k: path.parent / (k + ".png")
            for k in ("front", "left", "right", "back", "top")
        }
        if not all(q.exists() for q in images.values()):
            continue
        n = Image.open(path).width
        try:
            vs = prepare(images, n, aligned=True)
        except ValueError:
            continue
        try:
            m, r = proposal(vs)
        except ValueError as exc:
            writer.writerow([path.parent, n, False, str(exc)])
        else:
            print(path.parent, r)
            writer.writerow([path.parent, n, True, r["parts"]])
