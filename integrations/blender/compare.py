"""Create a self-contained visual review sheet without invoking the evaluator."""

import base64
import sys
from pathlib import Path


def png(path):
    return "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode()


def write_sheet(refs, folder):
    rows = []
    for name, reference in refs.items():
        rendered = folder / f"{name}.png"
        rows.append(
            f'<section><h2>{name}</h2><div><img alt="Reference {name}" src="{png(reference)}">'
            f'<img alt="Blender {name}" src="{png(rendered)}"></div></section>'
        )
    extra = []
    for name in ("front", "left", "back", "right", "top"):
        rendered = folder / f"{name}.png"
        if name not in refs and rendered.is_file():
            extra.append(
                f'<article><h2>{name}</h2><img alt="Blender {name}" src="{png(rendered)}"></article>'
            )
    checks = ""
    if extra:
        checks = (
            "<h2>Additional checks</h2>"
            "<p>These views have renders only, with no reference images to compare.</p>"
            f"<div>{''.join(extra)}</div>"
        )
    oblique = png(folder / "oblique.png")
    html = f"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Blender · Geometry review</title>
<style>
body{{font:16px system-ui;background:#11151b;color:#eff4fa;margin:auto;max-width:820px;padding:16px}}
header,div,nav{{display:grid;grid-template-columns:1fr 1fr;gap:12px;align-items:center}}
header img{{background:#202935}} img{{width:100%;display:block;background:#373c43;border-radius:8px}}
h2{{font-size:14px;text-transform:uppercase;letter-spacing:2px;color:#a3cde9}}
nav{{position:sticky;top:0;background:#11151b;padding:12px 0;text-align:center}}
p{{color:#bdc6d3;line-height:1.6}} section{{margin-bottom:26px}}
</style><header><article><h1>Geometry review</h1>
<p>Compare silhouettes, proportions and details from the same view. Lighting can differ between the two columns.</p>
</article><img alt="Oblique view" src="{oblique}"></header>
<main><nav><strong>Reference</strong><strong>Blender · Metal</strong></nav>
{"".join(rows)}</main>{checks}</html>"""
    with (folder / "review.html").open("x", encoding="utf-8") as stream:
        stream.write(html)


if __name__ == "__main__":
    images, folder = map(Path, sys.argv[1:])
    names = ("front", "left", "back", "right", "top", "bottom")
    write_sheet(
        {k: images / f"{k}.png" for k in names if (images / f"{k}.png").is_file()},
        folder,
    )
