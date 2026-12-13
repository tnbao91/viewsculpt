"""Record the digest of the release wheel selected by the manifest."""

import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

root = Path(__file__).resolve().parents[1]
manifest = "viewsculpt/release/manifest.json"
release = json.loads((root / "src" / manifest).read_bytes())
wheel = root / "dist" / f"viewsculpt-{release['version']}-py3-none-any.whl"
with ZipFile(wheel) as bundle:
    if json.loads(bundle.read(manifest)) != release:
        raise RuntimeError("Wheel manifest differs from the selected release")
line = f"{hashlib.sha256(wheel.read_bytes()).hexdigest()}  {wheel.name}"
wheel.with_suffix(".whl.sha256").write_text(line + "\n")
print(line)
