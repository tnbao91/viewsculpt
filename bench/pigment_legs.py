import csv

import numpy as np
from body_probe import grid
from pigment_cases import Mesh, out, shape
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage as nd


def parts(a):
    lab, n = nd.label(a)
    return sorted(
        [int(k) for k in np.bincount(lab.ravel())[1:] if k >= 25], reverse=True
    )


def check():
    models = {
        "Reference": shape("spot"),
        "audit.19": Mesh.load(out / "relief19-spot.glb"),
        "audit.20": Mesh.load(out / "pigment-spot.glb"),
    }
    vols = [grid(obj, 192, 0, 192) for obj in models.values()]
    ys = np.flatnonzero([len(parts(a)) >= 4 for a in vols[0]])
    print(ys)
    if not len(ys):
        return
    folder = out / "release"
    with (folder / "spot-feet.csv").open("w") as f:
        w = csv.writer(f)
        w.writerow(["y", "model", "components", "missing", "extra", "iou"])
        for name, vol in zip(models, vols, strict=True):
            ious = []
            counts = []
            for y in ys:
                a, b = vols[0][y], vol[y]
                iou = (a & b).sum() / (a | b).sum()
                counts.append(len(parts(b)))
                ious.append(iou)
                w.writerow([y, name, counts[-1], (a & ~b).sum(), (b & ~a).sum(), iou])
            print(name, np.mean(ious), np.unique(counts, return_counts=True))
    rows = np.unique(np.percentile(ys, [0, 25, 80], method="nearest")).astype(int)
    sheet = Image.new("RGB", (3 * 380, len(rows) * 246), "#182029")
    d = ImageDraw.Draw(sheet)
    for i, y in enumerate(rows):
        for j, (name, vol) in enumerate(zip(models, vols, strict=True)):
            a, b = vols[0][y], vol[y]
            img = np.full((*a.shape, 3), [24, 32, 41], dtype="uint8")
            img[a & b] = [194, 208, 216]
            img[a & ~b] = [255, 92, 100]
            img[b & ~a] = [55, 212, 226]
            thumb = (
                Image.fromarray(img)
                .crop((5, 44, 187, 148))
                .resize((364, 208), 0)
            )
            sheet.paste(thumb, (j * 380 + 8, i * 246 + 30))
            d.text(
                (j * 380 + 10, i * 246 + 6),
                f"{name}   /   y = {y}   /   {len(parts(b))} parts",
                font=ImageFont.load_default(size=16),
                fill="white",
            )
    sheet.save(folder / "spot-feet.png")


if __name__ == "__main__":
    check()
