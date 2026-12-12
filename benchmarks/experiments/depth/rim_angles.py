"""Compare the robot at new angles and show the independent keypad test."""

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from plane_review import Mesh, dest, photo, read, review, samples, target, verify
from rim_review import out


def run():
    folder = dest / "pad/auto"
    prior = next(
        folder / r["path"]
        for r in read(folder / "run.json")["options"]
        if not r["path"].startswith("nested/") and r["accepted"]
    )
    sheet = Image.new("RGB", (1080, 840), "#1a222e")
    draw = ImageDraw.Draw(sheet)
    for i, title in enumerate(["Reference", "Before", "After"]):
        draw.text(
            (360 * i + 14, 8), title, fill="white", font=ImageFont.load_default(size=22)
        )
    for j, (tag, angle) in enumerate([("robot", -43), ("robot", 41), ("pad", -39)]):
        gt = target(tag)
        paths = [out / tag / "before.glb", out / tag / "after.glb"]
        if tag == "pad":
            paths[0] = prior
            (out / tag / "pre-nested.glb").write_bytes(prior.read_bytes())
        for i, m in enumerate([gt, *map(Mesh.load, paths)]):
            if tag == "pad" and i:
                print(prior, verify(m, 2), review(m, dict(samples(gt))).round(5))
            n = 640 if tag == "robot" else 362
            im = photo(*m.render(angle, n))
            x = (
                round(n * 0.5 + np.sin(np.deg2rad(-angle)) * 55)
                if tag == "robot"
                else n // 2
            )
            y = 180
            crop = im.crop((x - 177, y - 114, x + 177, y + 114))
            pos = (360 * i + 3, 72 + j * 263)
            sheet.paste(crop, pos, crop)
            draw.text(
                (pos[0] + 6, pos[1] - 24),
                f"{tag}   /   {angle}°",
                font=ImageFont.load_default(size=16),
                fill="#89e5db",
            )
    sheet.save(out / "angles.png")


if __name__ == "__main__":
    run()
