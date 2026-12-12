import csv
from pathlib import Path

from solid80_cases import names, root

from viewsculpt import prepare
from viewsculpt.round_profile import proposals

with (root / "release/screen.csv").open("w") as f:
    w = csv.writer(f)
    w.writerow(["location", "fit", "error"])
    for r in csv.DictReader(open("audit/sweep79/release/archive.csv")):
        p = Path(r["path"])
        from PIL import Image

        size = Image.open(p / "front.png").width
        vs = prepare({k: p / (k + ".png") for k in names}, size, aligned=True)
        result = next(proposals(vs), None)
        if result is not None:
            print(p, result[3:], flush=True)
        w.writerow([p, result is not None, result[3] if result else None])
