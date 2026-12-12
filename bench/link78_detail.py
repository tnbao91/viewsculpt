import csv

from link78_score import Mesh, dst, np, reference, root
from PIL import Image, ImageDraw, ImageFont

from viewsculpt.mesh import render, rotation


def meshes(t):
    return [Mesh.load(reference(t))] + [
        Mesh.load(root / t / (k + ".glb")) for k in ("standard", "revised")
    ]


chair = meshes("SheenChair-base")
for key, rect in [("front", np.s_[36:68, 48:144]), ("top", np.s_[52:66, 56:136])]:
    zs = np.stack([m.render(key, 192)[0][rect] for m in chair])
    ok = np.isfinite(zs).all(0)
    print(key, ok.sum(), ok.size, abs(zs[:, ok] - zs[0, ok]).mean(1))
lamp = meshes("Lantern-base")
img = Image.new("RGB", (960, 680), "#0f1925")
draw = ImageDraw.Draw(img)
for j, label in enumerate(["Reference", "Audit 77", "Audit 78.1"]):
    draw.text((320 * j + 14, 7), label, font=ImageFont.load_default(size=20))
with (dst / "wire.csv").open("w") as fp:
    w = csv.writer(fp)
    w.writerow(["yaw", "version", "tp", "fp", "fn", "iou", "recall"])
    totals = np.zeros((2, 3))
    for i, yaw in enumerate([0, 45, -45, 60, -60, 135, -135, 180]):
        masks = []
        for j, m in enumerate(lamp):
            z, N = render(
                (m.vertices * 96 - [36, 50, 0]) * 20, m.faces, rotation(yaw), 320
            )
            masks.append(np.isfinite(z[100:220, 110:210]))
            if i < 2:
                c = 60 + 183 * np.maximum(0, N @ [-0.45, 0.54, 0.71])
                img.paste(
                    Image.fromarray(
                        np.where(
                            np.isfinite(z[..., None]),
                            c[..., None] * [0.92, 0.97, 1],
                            [15, 25, 37],
                        ).astype("uint8")
                    ),
                    (320 * j, 40 + i * 320),
                )
        a = masks[0]
        for j, b in enumerate(masks[1:]):
            tp, fp1, fn = (a & b).sum(), (~a & b).sum(), (a & ~b).sum()
            totals[j] += [tp, fp1, fn]
            w.writerow([yaw, 77 + j, tp, fp1, fn, tp / (tp + fp1 + fn), tp / (tp + fn)])
    for tp, fp1, fn in totals:
        print(
            tp,
            fp1,
            fn,
            tp / (tp + fp1 + fn),
            tp / (tp + fn),
            tp / (tp + fp1) if tp + fp1 else None,
        )
img.save(dst / "wire.png")
