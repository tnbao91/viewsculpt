"""Run with a fresh interpreter containing only the installed wheel and its dependencies."""

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import viewsculpt

root = Path(__file__).resolve().parents[1]
package = Path(viewsculpt.__file__).resolve().parent
if not package.is_relative_to(Path(sys.prefix).resolve()) or package.is_relative_to(
    root / "src"
):
    raise RuntimeError(f"Expected installed wheel, got {package}")
if not (package / "inference/MoGe.swift").is_file():
    raise RuntimeError("Missing Swift adapter")

with tempfile.TemporaryDirectory() as tmp:
    target = Path(tmp) / "knight.glb"
    cli = Path(sys.executable).parent / "viewsculpt"
    subprocess.run(
        [
            cli,
            "build",
            root / "examples/assets/knight/input.webp",
            "--cpu",
            "--size",
            "192",
            "-o",
            target,
        ],
        cwd=tmp,
        check=True,
    )
    report = json.loads(target.with_suffix(".json").read_text())
    mesh = viewsculpt.Mesh.load(target)
    if (
        not len(mesh.faces)
        or len(mesh.faces) != report["triangles"]
        or report["normal_views"]
    ):
        raise RuntimeError("CPU mesh and report disagree")
    print(f"Wheel OK: {len(mesh.faces)} triangles")
