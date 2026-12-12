"""Check the installed CLI without downloading a model on CI."""

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import trimesh

import viewsculpt

root = Path(__file__).resolve().parents[1]
package = Path(viewsculpt.__file__).resolve().parent
if not package.is_relative_to(Path(sys.prefix).resolve()) or package.is_relative_to(
    root / "src"
):
    raise RuntimeError(f"Expected installed wheel, got {package}")
legacy = {
    "appearance",
    "geometry",
    "inference",
    "refinement",
    "fusion",
    "mesh",
    "inputs",
    "_compat.py",
    "result.py",
    "pipeline.py",
    "providers.py",
}
unexpected = legacy.intersection(p.name for p in package.iterdir())
if unexpected:
    raise RuntimeError(f"Research code in production wheel: {unexpected}")
files = {p.name for p in (package / "rendering").iterdir() if p.is_file()}
if files != {"__init__.py", "metal.py", "Geometry.swift"}:
    raise RuntimeError(f"Unexpected rendering package contents {files}")
with tempfile.TemporaryDirectory() as tmp:
    target = Path(tmp) / "test.glb"
    cli = Path(sys.executable).parent / "viewsculpt"
    assert not hasattr(viewsculpt, "reconstruct")
    for args in (
        ["build"],
        ["evaluate", target, target],
        ["evaluate", target],
    ):
        result = subprocess.run([cli, *args], cwd=tmp, capture_output=True, text=True)
        assert result.returncode == 2 and not target.exists(), result.stderr
    trimesh.creation.box().export(target)
    original = target.read_bytes()
    report = subprocess.check_output([cli, "evaluate", target], cwd=tmp, text=True)
    assert json.loads(report)["triangles"] == 12
    assert target.read_bytes() == original
    print("Wheel OK. Read-only GLB evaluation works without research dependencies.")
