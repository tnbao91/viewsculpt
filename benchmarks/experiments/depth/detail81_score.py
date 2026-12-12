import json

from detail81_hold import blind, dst, fresh, hold, sealed
from link78_score import conflicts, samples, score, topology
from solid80 import Mesh, np, root, views
from solid80_render import Image, ImageDraw, draw, heat

from viewsculpt.mesh import raster


def measure(tags):
    sheet = Image.new("RGB", (5 * 224, 34 + 224 * len(tags)), "#0f1925")
    d = ImageDraw.Draw(sheet)
    for i, label in enumerate(
        ["Reference", "80.2", "81.3", "Depth error 80.2", "Depth error 81.3"]
    ):
        d.text((i * 224 + 8, 8), label, font_size=16)
    rows = {}
    for j, t in enumerate(tags):
        folder = (
            dst if t in hold or t in blind or t in fresh or t in sealed else root
        ) / t
        ref = Mesh.load(folder / "truth.glb")
        vs = views(folder)
        gt = list(samples(ref))[5:]
        rows[t] = {}
        yaw = 42 if t in ("Letter", "Chalk", "Loop", "Slot", "Tray") else -43
        if t in ("Inset", "Pocket"):
            yaw = 17
        img, z = draw(ref, yaw, 19, 224)
        y = 34 + j * 224
        sheet.paste(img, (0, y))
        d.text((6, y + 2), t, font_size=15)
        for k, mode in enumerate(["old", "new"]):
            m = Mesh.load(dst / (t + mode + ".glb"))
            assert not len(conflicts(m.vertices, m.faces)[0])
            vals = [score(a, b) for (_, a), (_, b) in zip(gt, list(samples(m))[5:])]
            r = rows[t][mode] = {
                v: float(np.mean([q[v] for q in vals]))
                for v in ("depth_mae", "iou", "normal_deg")
            }
            r["topology"] = list(map(int, topology(m.vertices, m.faces)))
            r["angles"] = list(map(float, [q["depth_mae"] for q in vals]))
            r["mask_errors"] = [
                int((np.isfinite(m.render(v.name, 192)[0]) != v.mask).sum()) for v in vs
            ]
            img, q = draw(m, yaw, 19, 224)
            sheet.paste(img, ((k + 1) * 224, y))
            sheet.paste(heat(z, q), ((k + 3) * 224, y))
            if t in ("Letter", "Chalk", "Stamp", "Print"):
                v = vs[2 if t == "Chalk" else 0]
                target = np.array(
                    dict(
                        Letter=[20] * 3,
                        Chalk=[30] * 3,
                        Stamp=[25, 37, 151],
                        Print=[25, 37, 151],
                    )[t]
                )
                _, rgb = raster(
                    m.vertices @ v.R.T * 96, m.faces, m.colors[:, :3].astype(float), 192
                )
                a = (v.rgb == target).all(2)
                b = np.linalg.norm(rgb - target, axis=2) < 25
                roi = np.zeros_like(a)
                roi[33:83, 68:120] = True
                r["ink_iou"] = float((a & b & roi).sum() / ((a | b) & roi).sum())
                for index, pix in [(0, v.rgb), (k + 1, rgb)]:
                    crop = Image.fromarray(pix[33:83, 68:120].astype("uint8")).resize(
                        (104, 100)
                    )
                    crop.save(dst / (t + str(index) + ".png"))
            print(
                t,
                mode,
                [round(r[v], 4) for v in ("depth_mae", "iou", "normal_deg")],
                r["topology"],
                r.get("ink_iou"),
                flush=True,
            )
    return sheet, rows


if __name__ == "__main__":
    data = {}
    for name, tags in [
        ("pilot", ["Letter", "Chalk", "Loop", "Inset"]),
        ("hold", list(hold)),
    ]:
        sheet, rows = measure(tags)
        sheet.save(dst / "release" / (name + ".png"))
        data.update(rows)
    (dst / "release/metrics.json").write_text(json.dumps(data, indent=2))
    ink = Image.new("RGB", (312, 300))
    for j, t in enumerate(["Letter", "Chalk", "Stamp"]):
        for k in range(3):
            ink.paste(Image.open(dst / (t + str(k) + ".png")), (104 * k, 100 * j))
    ink.save(dst / "release/ink.png")
