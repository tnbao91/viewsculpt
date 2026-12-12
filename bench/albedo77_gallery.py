import json
import time

import numpy as np
from albedo77 import c, dst, root, tags
from albedo77_extra import extra
from albedo77_score import assess, save
from PIL import Image, ImageDraw, ImageFont

from viewsculpt import Mesh
from viewsculpt.multiview import topology
from viewsculpt.surface import conflicts

alltags = tags + list(extra)
rows = []
summary = []
database = {}
for t in alltags:
    p = root / t
    for _ in range(240):
        if (p / "revised.json").exists():
            break
        time.sleep(1)
    info = json.loads((p / "revised.json").read_text())["albedo"]
    m = Mesh.load(p / "revised.glb")
    bad, stats = conflicts(m.vertices, m.faces)
    parts, holes = topology(m.vertices, m.faces)
    frame = Image.new("RGB", (960, 192), "#0f1a27")
    for i, k in enumerate(c.names):
        a = Image.open((p if t in extra else c.root / t) / (k + ".png"))
        frame.paste(a, (192 * i, 0), a.getchannel("A"))
    frame.save(dst / (t + "-inputs.png"))
    database[t] = dict(selected=info["selected"], pairs=info.get("pairs", 0))
    for mode in ["standard", "revised"]:
        r = assess(t, mode, extra.get(t), True)
        rows.extend(r)
        database[t][mode] = r
        summary.append(
            dict(
                tag=t,
                mode=mode,
                selected=mode == "revised" and info["selected"],
                **{
                    k: np.mean([a[k] for a in r[5:]])
                    for k in ["mae", "scaled", "relit", "depth", "iou"]
                },
                parts=parts,
                holes=holes,
                **stats,
            )
        )
    print(
        t,
        info["selected"],
        np.round([[r["mae"], r["scaled"], r["relit"]] for r in summary[-2:]], 2),
        stats,
        flush=True,
    )
    save(dst / "summary.csv", summary)
save(dst / "angles.csv", rows)
(dst / "data.js").write_text("const db=" + json.dumps(database, allow_nan=False))
for part in [summary[:20], summary[20:], summary]:
    print(
        len(part) // 2,
        np.mean(
            np.array(
                [
                    [a[k] for k in ["mae", "scaled", "relit", "depth", "iou"]]
                    for a in part
                ]
            ).reshape(-1, 2, 5),
            0,
        ),
    )


def panel(items, filename, relit):
    n = 234
    img = Image.new("RGB", (4 * n, 36 + len(items) * n), "#0f1a27")
    pen = ImageDraw.Draw(img)
    font = ImageFont.load_default(size=17)
    for i, h in enumerate(["Front input", "Reference", "Audit .76.3", "Audit .77"]):
        pen.text(
            (n * i + 8, 6),
            h,
            font=font,
            fill=["white", "#9ddaf9", "#f0b058", "#63edc7"][i],
        )
    for j, (t, k) in enumerate(items):
        a = Image.open(dst / (t + "-inputs.png")).crop((0, 0, 192, 192))
        for i, m in enumerate(["input", "ref", "standard", "revised"]):
            frame = (
                a
                if not i
                else Image.open(dst / t / (k + "-" + m + ".png")).crop(
                    (0, relit * 192, 192, 192 * (relit + 1))
                )
            )
            img.paste(frame.resize((n, n)), (n * i, 36 + j * n))
        pen.text((8, 37 + n * j), t.replace("-base", ""), font=font, fill="white")
    img.save(dst / filename)


panel(
    [
        (t + "-base", k)
        for t, k in [
            ("Avocado", "new6"),
            ("BarramundiFish", "new11"),
            ("Corset", "new0"),
            ("BoomBox", "new11"),
            ("FlightHelmet", "new6"),
        ]
    ],
    "compare.png",
    0,
)
panel(
    [
        (t + "-base", k)
        for t, k in [
            ("AvocadoTurn", "new0"),
            ("Lantern", "new6"),
            ("SheenChair", "new11"),
            ("SciFiHelmet", "new6"),
        ]
    ],
    "relit.png",
    1,
)
