"""Measure exported surface orientation and depth with separate reference meshes."""

import csv
import shutil
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from plane_review import names, samples, score
from rim_trial import Mesh, case, metrics, photo, read, root, target, verify

from audit import plot

out = root / "release"


def review(tags):
    out.mkdir(exist_ok=True)
    rows = []
    stats = []
    for tag in tags:
        path, vs, v, p = case(tag)
        folder = root / "aligned" / tag
        decision = read(folder / "decision.json")
        selected = decision["selected"]
        final = folder / selected if selected else path
        ref = target(tag)
        refs = dict(samples(ref))
        expected = verify(Mesh.load(path), None)["euler"]
        images = {"Target": ref}
        original = ref.render(v.name, 768)
        dst = out / tag
        dst.mkdir(exist_ok=True)
        shutil.copy(folder / "decision.json", dst)
        for name, file in [("Before", path), ("After", final)]:
            item = dst / (name.lower() + ".glb")
            shutil.copy(file, item)
            obj = Mesh.load(item)
            images[name] = obj
            checks = verify(obj, expected)
            a, b, c = metrics(obj, v, p, original)
            for key, sample in samples(obj):
                rows.append(
                    dict(
                        tag=tag,
                        method=name,
                        angle=key,
                        group="input" if key in names else "novel",
                        **score(refs[key], sample),
                    )
                )
            stats.append(
                dict(
                    tag=tag,
                    method=name,
                    **checks,
                    depth=a,
                    angle=b,
                    p95=c,
                    **{
                        k: np.mean([r[k] for r in rows[-12:]])
                        for k in ["depth_mae", "normal_deg", "detail_corr", "iou"]
                    },
                )
            )
            print(
                tag,
                name,
                selected,
                np.round(list(stats[-1].values())[-7:], 5),
                flush=True,
            )
        assert all(
            np.array_equal(
                *[
                    np.isfinite(images[k].render(a.name, 192)[0])
                    for k in ["Before", "After"]
                ]
            )
            for a in vs
        )
        plot(f"rim/release/{tag}/masks.png", images, [*names, -43, 40], errors=True)
    for name, data in [("scores", rows), ("summary", stats)]:
        with (out / (name + ".csv")).open("w") as f:
            w = csv.DictWriter(f, fieldnames=data[0])
            w.writeheader()
            w.writerows(data)
    changed = [
        r["tag"]
        for r in stats[::2]
        if read(out / r["tag"] / "decision.json")["selected"]
    ]
    if not changed:
        return
    sheet = Image.new("RGB", (1110, 44 + 244 * len(changed)), "#1a222e")
    d = ImageDraw.Draw(sheet)
    for i, title in enumerate(["Reference", "Before", "After"]):
        d.text(
            (i * 370 + 14, 8), title, font=ImageFont.load_default(size=22), fill="white"
        )
    for j, tag in enumerate(changed):
        _, _, view, p = case(tag)
        for i, name in enumerate(["reference", "before", "after"]):
            obj = target(tag) if not i else Mesh.load(out / tag / (name + ".glb"))
            im = photo(*obj.render(view.name, 1152))
            x = round((p["u"] + 0.5 - p["width"]) * 6)
            y = round((p["v"] + 0.5 + p["height"]) * 6)
            crop = im.crop((x - 35, y - 159, x + 329, y + 49))
            pos = (370 * i + 3, 244 * j + 68)
            sheet.paste(crop, pos, crop)
            d.text(
                (pos[0] + 4, pos[1] - 24),
                tag + "   /   6x",
                font=ImageFont.load_default(size=17),
                fill="#89e5db",
            )
    sheet.save(out / "comparison.png")


if __name__ == "__main__":
    review(
        sys.argv[1:]
        or ["robot", "keys", "mixed", "switches", "radio", "console", "pad"]
    )
