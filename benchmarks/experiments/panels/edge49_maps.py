"""Five input and twelve novel renders. Compare signed silhouette and depth errors."""

import sys

import numpy as np
from edge49_case import Mesh, dst, model, tags
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import uniform_filter
from transfer_review import samples


def build(tag):
    data = [
        dict(samples(m))
        for m in (
            model(tag),
            Mesh.load(dst / f"{tag}-before.glb"),
            Mesh.load(dst / f"{tag}.glb"),
        )
    ]
    sheet = Image.new("RGB", (192 * 6, 192 * 17))
    for i, k in enumerate(data[0]):
        gt = data[0][k][0]
        ref = np.isfinite(gt)
        errors = []
        for j, D in enumerate(data):
            z, n = D[k]
            mask = np.isfinite(z)
            shade = np.clip(65 + 181 * np.maximum(n @ [-0.49, 0.62, 0.61], 0), 0, 255)
            img = np.where(
                mask[:, :, None], shade[:, :, None] * [0.93, 0.98, 1], [13, 23, 34]
            )
            sheet.paste(Image.fromarray(img.astype("uint8")), (192 * j, 192 * i))
            if j:
                errors.append(mask ^ ref)
                heat = np.full((192, 192, 3), [13, 23, 34], dtype=np.uint8)
                ok = mask & ref
                d = np.minimum(abs(z[ok] - gt[ok]) / 2, 1)[:, None]
                heat[ok] = [32, 45, 60] + d * [221, 133, -18]
                heat[ref & ~mask] = [255, 62, 118]
                heat[mask & ~ref] = [46, 213, 234]
                sheet.paste(Image.fromarray(heat), ((j + 2) * 192, 192 * i))
        old, new = errors
        mapping = np.full((192, 192, 3), [13, 23, 34], dtype="uint8")
        mapping[ref] = [54, 75, 91]
        mapping[old & new] = [255, 183, 48]
        mapping[old & ~new] = [55, 255, 172]
        mapping[~old & new] = [255, 70, 118]
        sheet.paste(Image.fromarray(mapping), (5 * 192, 192 * i))
    sheet.save(dst / f"{tag}.webp", lossless=True, method=2)
    print(tag, flush=True)


def panels():
    font = ImageFont.load_default(size=17)
    headers = [
        "Target",
        "Audit.48",
        "Audit.49",
        "Depth  /  48",
        "Depth  /  49",
        "Contour",
    ]
    page = Image.new("RGB", (192 * 6, len(tags) * 192 + 42), "#0d1722")
    masks = Image.new("RGB", (192 * 5 + 106, len(tags) * 192 + 42), "#0d1722")
    zoom = Image.new("RGB", (192 * 5, 192 * len(tags) + 42), "#0d1722")
    for frame, labels, start in [
        (page, headers, 0),
        (masks, ["Front", "Left", "Back", "Right", "Top"], 106),
        (zoom, ["Input", "Target", "Audit.48", "Audit.49", "Contour"], 0),
    ]:
        for j, name in enumerate(labels):
            ImageDraw.Draw(frame).text((start + 192 * j + 12, 10), name, font=font)
    for i, t in enumerate(tags):
        y = 42 + i * 192
        with Image.open(dst / f"{t}.webp") as img:
            row = 5
            page.paste(img.crop((0, row * 192, 1152, (row + 1) * 192)), (0, y))
            dr = ImageDraw.Draw(page)
            dr.text((4, y), t, font=font, fill="#78e7dd")
            best = None
            for j, name in enumerate(("front", "left", "back", "right", "top")):
                tile = img.crop((960, j * 192, 1152, (j + 1) * 192))
                masks.paste(tile, (106 + j * 192, y))
                d = np.asarray(tile)
                gain = d[:, :, 1] == 255
                miss = d[:, :, 0] == 255
                field = uniform_filter(
                    (gain | miss).astype(float), size=48, mode="constant"
                )
                r, c = np.unravel_index(field.argmax(), field.shape)
                if best is None or field.max() > best[0]:
                    best = (
                        field.max(),
                        j,
                        name,
                        np.clip(r, 24, 168),
                        np.clip(c, 24, 168),
                    )
                ImageDraw.Draw(masks).text(
                    (112 + j * 192, y),
                    f"{gain.sum() + miss.sum()} / {miss.sum()}",
                    font=font,
                )
            ImageDraw.Draw(masks).text((8, y + 78), t, font=font, fill="#78e7dd")
            _, j, name, r, c = best
            for col, k in enumerate([0, 0, 1, 2, 5]):
                x0 = k * 192
                y0 = j * 192
                if col == 0:
                    tile = img.crop((0, y0, 192, y0 + 192))
                    d = ImageDraw.Draw(tile)
                    d.rectangle((c - 24, r - 24, c + 23, r + 23), outline="#72efdc")
                    d.text((2, 0), t + " / " + name, font=font, fill="#80f6dc")
                else:
                    tile = img.crop(
                        (x0 + c - 24, y0 + r - 24, x0 + c + 24, y0 + r + 24)
                    ).resize((192, 192), Image.Resampling.NEAREST)
                zoom.paste(tile, (col * 192, y))
        for frame in (page, masks, zoom):
            ImageDraw.Draw(frame).line((0, y - 1, frame.width, y - 1), fill="#354458")
    page.save(dst / "compare.png")
    masks.save(dst / "masks.png")
    zoom.save(dst / "zoom.png")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        for t in sys.argv[1:]:
            build(t)
    else:
        panels()
