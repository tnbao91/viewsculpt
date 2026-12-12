"""Matched renders of both geometry exports and their reference."""

from pathlib import Path

from frame88 import release as d
from link78_score import reference
from PIL import Image
from solid80_render import Mesh, draw, heat

dest = d / "views"
dest.mkdir(exist_ok=True)
for i, t in enumerate(["SheenChair", "SheenChairYaw"]):
    models = [
        Mesh.load(reference(t + "-base")),
        Mesh.load(Path("audit/round87/release") / (t + "-final.glb")),
        Mesh.load(d / (t + "-final.glb")),
    ]
    for pitch in [-90, -26, 0, 34]:
        for yaw in range(0, 360, 15):
            (a, x), (b, y), (c, z) = [draw(m, yaw, pitch, 416) for m in models]
            for variant, images in enumerate(((a, b, c), (a, heat(x, y), heat(x, z)))):
                image = Image.new("RGB", (1248, 416))
                for j, tile in enumerate(images):
                    image.paste(tile, (416 * j, 0))
                image.save(dest / f"{i}_{pitch}_{yaw}_{variant}.webp", quality=93)
