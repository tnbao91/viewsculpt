"""Reconstruction output and export helpers."""

import json
from dataclasses import dataclass
from pathlib import Path

from .mesh import Mesh


@dataclass
class Result:
    mesh: Mesh
    report: dict
    original: Mesh | None = None

    def section_alternatives(self):
        """Yield uncolored one-to-one interpretations when the input is ambiguous."""
        from .geometry.matching import checked_mesh

        for boxes in self.report.get("sections", {}).get("alternatives", []):
            yield checked_mesh(boxes, self.report["size"])

    def save(self, path, *, unlit=False, flat=False):
        path = Path(path)
        if path.suffix.lower() != ".glb":
            raise ValueError("Output must be a .glb")
        path.parent.mkdir(parents=True, exist_ok=True)
        if self.original is not None:
            self.original.save(path.with_suffix(".original.glb"))
        self.mesh.save(path, unlit=unlit, flat=flat, srgb="albedo" in self.report)
        path.with_suffix(".json").write_text(
            json.dumps(self.report, indent=2, allow_nan=False)
        )
        return path
