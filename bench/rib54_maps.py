"""Show all five input mask errors and depths in the most relevant view."""

import csv

from PIL import Image, ImageDraw, ImageFont
from rib54_run import dst, names


def build(tags, out):
    font = ImageFont.load_default(size=17)
    width = 192 * 6
    sheets = [
        Image.new("RGB", (width, len(tags) * 192 + 43), "#0d1722") for _ in range(2)
    ]
    for page, caption in zip(
        sheets,
        [
            [
                "Reference",
                "Audit.53",
                "Audit.54",
                "Depth .53",
                "Depth .54",
                "Mask errors",
            ],
            ["Model", *names],
        ],
        strict=True,
    ):
        for j, k in enumerate(caption):
            ImageDraw.Draw(page).text((192 * j + 12, 11), k, font=font)
    for i, t in enumerate(tags):
        with Image.open(dst / f"{t}.webp") as source:
            pair = list(csv.DictReader((dst / f"{t}-scores.csv").open()))[17:22]
            k = {"flank": 1, "rear": 2}.get(t, 0)
            y = 43 + i * 192
            sheets[0].paste(source.crop((0, k * 192, width, (k + 1) * 192)), (0, y))
            for j in range(5):
                sheets[1].paste(
                    source.crop((960, j * 192, 1152, (j + 1) * 192)), (192 + j * 192, y)
                )
                ImageDraw.Draw(sheets[1]).text(
                    (197 + j * 192, y + 5),
                    pair[j]["mask_xor"] + " px",
                    font=font,
                    fill="#ffb568",
                )
            for page in sheets:
                ImageDraw.Draw(page).text((7, y + 4), t, font=font, fill="#5fdfcd")
    for page, label in zip(sheets, ["depth", "masks"], strict=True):
        page.save(dst / f"{out}-{label}.png")


if __name__ == "__main__":
    build(["bin", "split", "pair", "flank"], "analysis")
    build(["blur-bin", "blur-locker", "blur-loft", "haze"], "blur")
    build(["triple", "rear", "inset", "softbar", "softlow", "bevel"], "transfer")
