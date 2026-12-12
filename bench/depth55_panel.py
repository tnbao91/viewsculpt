"""Compare the same light and viewpoint across the two GLBs and reference."""

import csv

import numpy as np
from depth55 import root
from depth55_cast import folder, tags
from PIL import Image, ImageDraw, ImageFont

from viewsculpt import Mesh


def read(t):
    return list(csv.DictReader((root / f"{t}.csv").open()))


for t in ["results", "cast", "deep", "shell"]:
    rows = sorted(read(t), key=lambda r: (r["tag"], r.get("gap", ""), r["stage"]))
    print(t)
    for k in ["depth", "normal", "mask", "photo", "floor"]:
        if k not in rows[0]:
            continue
        a = np.array(
            [
                float(r[k]) if k != "floor" else abs(float(r[k]) - float(r["truth"]))
                for r in rows
            ]
        ).reshape(-1, 2)
        print(k, a.mean(0), sum(a[:, 1] < a[:, 0]), sum(a[:, 1] > a[:, 0]))
for t in ["light", "stress"]:
    for gamma in [None] if t == "light" else ["1.0", "2.2"]:
        rows = [
            r
            for r in read(t)
            if r.get("gamma") == gamma and r.get("norm", "face") == "face"
        ]
        a = [
            abs(float(r["pred"]) - float(r["true"]))
            for r in rows
            if r["pred"] not in ("nan", "")
        ]
        print(
            t,
            gamma,
            len(a),
            np.mean(a),
            max(a),
            [
                (k, sum(r.get("rib") == k and r.get("status") == "fit" for r in rows))
                for k in ["True", "False"]
            ],
        )


def panel(group, name, method="shell"):
    n = 232
    image = Image.new("RGB", (4 * n, 42 + n * len(group)), "#0c1723")
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default(size=18)
    for j, title in enumerate(["Front input", "Reference", "Audit.54", "Shadow trial"]):
        draw.text(
            (j * n + 10, 9),
            title,
            font=font,
            fill=["white", "#53dfc9", "#ffae72", "#c9a0ff"][j],
        )
    for i, t in enumerate(group):
        tag, gap = t.split("-")
        p = folder / t
        y = 42 + n * i
        ref = root / tag / f"gap{gap}.glb"
        base = p / "base.glb"
        trial = p / method / "selected.glb"
        rgb = Image.open(p / "front.png").resize((n, n))
        image.paste(rgb, (0, y), rgb.getchannel("A"))
        draw.text((6, y + 1), t, font=font)
        for j, f in enumerate([ref, base, trial if trial.exists() else base]):
            m = Mesh.load(f)
            z, v = m.render(-48, n)
            g = 55 + 195 * np.maximum(0, v @ [-0.57, 0.62, 0.54])
            arr = np.where(
                np.isfinite(z)[:, :, None],
                g[:, :, None] * [0.92, 0.98, 1],
                [12, 23, 35],
            )
            image.paste(Image.fromarray(arr.astype("uint8")), ((j + 1) * n, y))
            if j == 2 and not trial.exists():
                draw.text((3 * n + 10, y + 1), "Rejected", fill="#ff9277", font=font)
            value = np.median(m.render("front", 192)[0][72:112, 58:72])
            draw.text(
                ((j + 1) * n + 10, y + n - 27), f"Floor Z  {value:.2f} px", font=font
            )
    image.save(root / name)


panel(["stile-2", "stile-10", "vault-10"], "sample.png")
panel(tags, "all.png")

panel(["stile-2", "stile-10", "vault-10"], "local.png", "deep")
