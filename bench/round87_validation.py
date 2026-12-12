"""Views reserved for the 87.3 wheel."""

from pathlib import Path

from material71_cases import render

for angle in (-8, 16, -29, 38):
    render(
        "SheenChair",
        folder=Path("audit/round87"),
        angle=angle,
        label=f"Yaw{angle}",
        light=(0.35, -0.47, 0.81),
    )
