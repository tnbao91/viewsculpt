"""Measure separated sections at all heights in the lower half."""

import json

import evidence61_sections as sections
from cross65_cases import cases, known, root

for t in known + list(cases):
    sections.target = root if t in cases else root / "replay"
    p = sections.target / t
    if not (p / "final.json").exists():
        continue
    if t in cases or json.loads((p / "final.json").read_text())["multiview"].get(
        "crossfit", {}
    ).get("accepted"):
        sections.check(t)
