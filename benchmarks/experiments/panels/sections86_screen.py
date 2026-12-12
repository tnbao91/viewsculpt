import json
from pathlib import Path

from PIL import Image

from viewsculpt import prepare
from viewsculpt.elliptic import evidence
from viewsculpt.paired_posts import trace
from viewsculpt.rim_depth import frames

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
    if not 96 <= n <= 320:
        continue
    profile = {}
    evidence(vs, facets=profile)
    for name, g, _, cut, w in frames(vs):
        if trace(g, cut, w) is not None:
            profile["posts"] = name
    report[str(path.parent)] = profile
print(len(report), [t for t, v in report.items() if v])
Path("audit/sections86/release/screen.json").write_text(json.dumps(report, indent=2))
