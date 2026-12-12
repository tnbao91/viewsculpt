"""Post-packaging test of unseen leg positions, illumination and yaw."""

from pathlib import Path

from frame88_cases import generate
from material71_cases import render

for name, slope, a, b, h, light in [
    ("Slim", 0.138, 27, 39, 24, (0.52, 0.41, 0.75)),
    ("Wide", 0.085, 34, 45, 16, (-0.46, -0.36, 0.81)),
]:
    for solid in (False, True):
        generate(name + ("Closed" if solid else "Open"), slope, solid, a, b, h, light)
for angle in (-12, 21, -36):
    render(
        "SheenChair",
        folder=Path("audit/frame88"),
        angle=angle,
        label=f"Yaw{angle}",
        light=(-0.38, 0.80, 0.46),
    )
