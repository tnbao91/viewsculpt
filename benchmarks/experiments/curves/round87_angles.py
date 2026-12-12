"""Fresh input directions and lighting after packaging 87.1."""

from pathlib import Path

from material71_cases import render

for angle in (10, -20, 32, -34):
    render(
        "SheenChair",
        folder=Path("audit/round87"),
        angle=angle,
        label=f"Yaw{angle}",
        light=(0.62, 0.53, 0.58),
    )
