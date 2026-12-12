"""Bundle the offline viewer and selected GLBs into one portable HTML file."""

import argparse
import base64
import gzip
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def pack(paths, output):
    models = {}
    for path in paths:
        if path.suffix.lower() != ".glb" or path.name in models:
            raise ValueError(f"Expected GLBs with unique filenames: {path}")
        data = gzip.compress(path.read_bytes(), compresslevel=2, mtime=0)
        models[path.name] = base64.b64encode(data).decode("ascii")

    html = (HERE / "index.html").read_text()
    css = (HERE / "style.css").read_text()
    js = (HERE / "bundle.js").read_text().replace("</script", "<\\/script")
    html = html.replace(
        '<link rel="stylesheet" href="style.css">', f"<style>{css}</style>"
    )
    payload = json.dumps(models).replace("<", "\\u003c")
    html = html.replace('id="models">{}', 'id="models">' + payload)
    html = html.replace('<script src="bundle.js"></script>', f"<script>{js}</script>")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as stream:
        stream.write(html)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", type=Path, nargs="*")
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=HERE.parent / "output/benchmarks/viewer.html",
    )
    args = parser.parse_args()
    try:
        pack(args.models, args.output)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(args.output)
