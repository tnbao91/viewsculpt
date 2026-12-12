import json
from pathlib import Path

from PIL import Image

from viewsculpt import prepare
from viewsculpt.elliptic import evidence

report = {}
for path in sorted(Path("audit").glob("*/*/top.png")):
    files = {
        k: path.parent / (k + ".png") for k in ("front", "left", "right", "back", "top")
    }
    if not all(f.is_file() for f in files.values()):
        continue
    with Image.open(path) as im:
        n = im.width
    try:
        vs = prepare(files, n, aligned=True)
    except ValueError:
        continue
    report[str(path.parent)] = evidence(vs)
print(len(report), [t for t, v in report.items() if v])
Path("audit/parallax85/release/screen.json").write_text(json.dumps(report, indent=2))
