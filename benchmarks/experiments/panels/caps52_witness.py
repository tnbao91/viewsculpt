"""Change only straight wall lengths. Compare smooth and locked vertex normals."""

import numpy as np
from caps52_run import dst, names, truth
from edge49_review import save
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import gaussian_filter

from viewsculpt.mesh import normals, render, rotation

m = truth("tall")
a = m.vertices * 96
b = a.copy()
x, y, z = a.T
active = (abs(y - 7) <= 14.01) & (abs(x + 3) <= 42.01) & (z > 12.01)
b[active, 2] -= 3
f = m.faces
normal = normals(a, f)


def gray(q, angle, locked):
    z, n = render(q, f, rotation(angle), 192, normal if locked else None)
    s = 72 + 115 * np.maximum(0, n @ [-0.57, 0.58, 0.60]) + 23 * n[:, :, 2]
    return np.where(np.isfinite(z), s, 0).round().astype("int16"), z


rows = []
sheet = Image.new("RGB", (4 * 288, 2 * 328), "#0c1723")
draw = ImageDraw.Draw(sheet)
for i, locked in enumerate([True, False]):
    for angle in list(names) + [55]:
        u, zu = gray(a, angle, locked)
        v, zv = gray(b, angle, locked)
        ok = np.isfinite(zu) & np.isfinite(zv)
        diff = abs(u - v)
        rows.append(
            dict(
                locked=locked,
                view=angle,
                gray_changed=(diff > 0).sum(),
                max_gray=diff.max(),
                depth_changed=(abs(zu[ok] - zv[ok]) > 0.1).sum(),
                mask_xor=(np.isfinite(zu) ^ np.isfinite(zv)).sum(),
            )
        )
        if angle in ["front", 55]:
            for j, g in enumerate([u, v]):
                pos = (j + 2 * (angle == 55)) * 288
                img = Image.fromarray(g.astype("uint8")).resize((288, 288))
                sheet.paste(img, (pos, 328 * i + 40))
                draw.text(
                    (pos + 8, 328 * i + 9),
                    ("Locked" if locked else "Smooth")
                    + f" / {angle} / "
                    + ("shorter" if j else "tall"),
                    font=ImageFont.load_default(size=18),
                )
save(dst / "witness.csv", rows)
sheet.save(dst / "witness.png")
print(np.unique(np.round(z[active], 3))[:8])

# Test if a supplementary view can separate two otherwise identical hypotheses.
angles = []
for angle in range(-85, 90, 5):
    u, zu = gray(a, angle, True)
    v, zv = gray(b, angle, True)
    assert np.array_equal(np.isfinite(zu), np.isfinite(zv))
    change = abs(
        gaussian_filter(u.astype(float), 1) - gaussian_filter(v.astype(float), 1)
    )
    angles.append(
        dict(
            angle=angle,
            changed=(u != v).sum(),
            blurred_gt_5=(change > 5).sum(),
            blurred_L1=change.sum(),
        )
    )
save(dst / "angles.csv", angles)
print(max(angles, key=lambda r: r["blurred_L1"]))
