"""Explicit local geometry providers. Neither runs a renderer or an AI model."""

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage as nd
from skimage.measure import approximate_polygon, find_contours

from viewsculpt.mesh import Mesh

BACKENDS = ("2mv", "sculta", "img2threejs")


def profiles(masks, fit_top):
    # Opposite cameras see mirrored silhouettes in orthographic projection.
    result = {
        "front": masks["front"] & masks["back"][:, ::-1],
        "side": masks["left"] & masks["right"][:, ::-1],
    }
    if fit_top:
        result["top"] = masks["top"]
    for axis, mask in result.items():
        if not mask.any():
            raise ValueError(
                f"No common {axis} silhouette. Check view alignment and orientation."
            )
    return result


def run_tool(command, folder):
    try:
        result = subprocess.run(
            command, cwd=folder, capture_output=True, text=True, timeout=90
        )
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError("Geometry provider exceeded 90 seconds") from exc
    if result.returncode:
        raise RuntimeError(
            f"{Path(command[0]).name} failed: {(result.stderr or result.stdout)[-900:]}"
        )


def carve(root, folder, views):
    tool = root / "img2threejs/forge/stage3_build/visual_hull.py"
    if not tool.is_file():
        raise FileNotFoundError("Run bash scripts/install_geometry.sh img2threejs")
    descriptor = dict(
        projection="orthographic",
        boundsSpace="component-local",
        bounds={"min": [-1] * 3, "max": [1] * 3},
        resolution=32,
        triangleBudget=400000,
        views=[],
    )
    for axis, mask in views.items():
        if len(mask) > 256:
            mask = np.asarray(
                Image.fromarray(mask).resize((256, 256), Image.Resampling.NEAREST)
            )
        rows = ["".join(row) for row in np.where(mask, "1", "0")]
        descriptor["views"].append(dict(axis=axis, mask=rows, confidence=1))
    (folder / "hull.json").write_text(json.dumps(descriptor))
    run_tool([sys.executable, "-I", tool, "hull.json", "--out", "surface.json"], folder)
    output = json.loads((folder / "surface.json").read_text())
    if not output["indices"]:
        raise ValueError("Empty img2threejs hull. Check masks and thin features.")
    return Mesh(
        np.array(output["vertices"], float),
        np.array(output["indices"], int).reshape(-1, 3),
    )


def polygon(mask):
    # One connected outline plus its holes. Never silently discard separate parts.
    if nd.label(mask)[1] != 1:
        raise ValueError(
            "Sculta requires a connected silhouette per axis. Check the masks or try img2threejs."
        )
    loops = find_contours(np.pad(mask, 1), 0.5)

    def area(ring):
        x, y = np.asarray(ring).T
        return x @ np.roll(y, -1) - y @ np.roll(x, -1)

    rings = []
    for loop in loops:
        points = approximate_polygon(loop, max(0.75, len(mask) / 300))[:-1]
        if len(points) < 3:
            points = loop[:-1]
        coords = (points[:, ::-1] - 1 - (len(mask) - 1) / 2) * [
            2 / len(mask),
            -2 / len(mask),
        ]
        rings.append(coords.round(7))
    rings.sort(key=lambda r: abs(area(r)), reverse=True)

    def encode(ring, hole):
        if (area(ring) > 0) == hole:
            ring = ring[::-1]
        return "[" + ",".join(f"({x:.7f},{y:.7f})" for x, y in ring) + "]"

    holes = ",".join(encode(r, True) for r in rings[1:])
    return f"extrude2d({encode(rings[0], False)},z0=-1.1,z1=1.1,holes=[{holes}])"


def intersect(root, folder, views):
    tool = root / "sculta/node_modules/.bin/sculta"
    if not tool.is_file():
        raise FileNotFoundError("Run bash scripts/install_geometry.sh sculta")
    # Sculta uses Z-up. Its GLB exporter maps (x,y,z) to (x,z,-y).
    lines = [
        f"face = {polygon(views['front'])} | rot(90,0,0)",
        f"side = {polygon(views['side'])} | rot(90,0,0) | rot(0,0,-90)",
    ]
    if "top" in views:
        lines.append(f"cap = {polygon(views['top'])}")
    lines.append(
        "shape = face | intersect(side)"
        + (" | intersect(cap)" if "top" in views else "")
    )
    (folder / "shape.sculta").write_text("\n".join(lines) + "\n")
    run_tool([tool, "eval", "--strict", "--out", "shape.glb", "shape.sculta"], folder)
    return Mesh.load(folder / "shape.glb")


def geometry(backend, folder, masks, fit_top):
    root = (
        Path(
            os.getenv("VIEWSCULPT_PROVIDERS_DIR")
            or Path(__file__).resolve().parents[2] / ".runtime/providers"
        )
        .expanduser()
        .resolve()
    )
    start = time.monotonic()
    views = profiles(masks, fit_top)
    fn = {"img2threejs": carve, "sculta": intersect}[backend]
    mesh = fn(root, folder, views)
    return mesh, dict(
        seconds=time.monotonic() - start, axes=list(views), algorithm=fn.__name__
    )
