"""Fresh input directions and lighting after packaging 87.2."""

from pathlib import Path

from material71_cases import render

for angle in (7, -17, 24, 41):
    render(
        "SheenChair",
        folder=Path("audit/round87"),
        angle=angle,
        label=f"Yaw{angle}",
        light=(-0.76, 0.24, 0.59),
    )
