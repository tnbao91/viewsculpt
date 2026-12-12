import csv
import json

import cross65_sweep_panel as panel
import radial66_hold as fresh
from general57 import Mesh, names
from PIL import Image
from radial66_trial import mat, old, root
from rib54_orbit import encode

cases_dir = root
dst = root / "release"
tags = [
    "WaterBottle-base",
    "WaterBottle-plain",
    "flask",
    *fresh.profiles,
    *mat.tags[:2],
]
(dst / "tags.json").write_text(json.dumps(tags))


def source(t):
    return (
        mat.images(t)
        if t in mat.tags
        else fresh.images(t)
        if t in fresh.profiles
        else old.images(t)
    )


for t in mat.tags[:2]:
    p = root / t
    for k in ["truth.glb", "standard.glb", "standard-score.csv", "final-score.csv"]:
        if not (p / k).exists():
            (p / k).symlink_to(
                ("../../light64/materials/" + t + "/" + k.replace("standard", "final"))
            )
panel.root = root
for group, out in [(tags[:3], "compare"), (tags[3:7], "transfer")]:
    panel.show(
        [(x, 37) for x in group],
        "release/" + out + ".png",
        "final",
        232,
        "Selected .66",
    )
rows = []
for t in tags:
    for mode in ["standard", "final"]:
        row = next(csv.DictReader((root / t / (mode + "-score.csv")).open()))
        row.update(mode=mode)
        rows.append(row)
with (dst / "summary.csv").open("w") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
stats = {}
for t in tags:
    p = cases_dir / t
    stats[t] = [
        f"{float(next(csv.DictReader((p / (k + '-score.csv')).open()))['novel_depth_mae']):.2f}"
        for k in ("standard", "final")
    ]
    payload = json.dumps(
        [encode(Mesh.load(p / (k + ".glb"))) for k in ("truth", "standard", "final")],
        separators=(",", ":"),
    )
    (dst / f"orbit-{t}.js").write_text(f'loadMeshes("{t}",{payload})')
    im = Image.new("RGB", (960, 192), "#111e2b")
    for i, k in enumerate(names):
        frame = Image.open(source(t)[k]).resize((192, 192), Image.Resampling.LANCZOS)
        im.paste(frame, (192 * i, 0), frame.getchannel("A"))
    im.save(dst / f"{t}-inputs.png")
s = (root.parent / "rib54/orbit.html").read_text()
s = (
    s.replace("__TAGS__", json.dumps(tags))
    .replace("AUDIT.54", "AUDIT.66")
    .replace("Audit.53", "Audit.65")
    .replace("Audit.54", "Audit.66")
    .replace("GLB .53", "GLB Audit.65")
    .replace("GLB .54", "GLB .66")
    .replace("compare.html", "summary.csv")
    .replace("So sánh 53 mẫu và bản đồ lỗi", "Kết quả 9 ca")
    .replace("shadows.png", "transfer.png")
    .replace("Bóng đổ", "Bốn ca mới")
)
s = s.replace("t+'.glb'", "'../'+t+'/final.glb'").replace(
    "t+'-before.glb'", "'../'+t+'/standard.glb'"
)
s = (
    s.replace("<details>", '<p id="mae"></p><details>')
    .replace("Năm ảnh đầu vào", "Ảnh đầu vào · Trước, trái, sau, phải, trên")
    .replace(
        "function change(){",
        "const scores=" + json.dumps(stats) + ";function change(){",
    )
    .replace(
        "const t=$('model').value",
        "const t=$('model').value; $('mae').textContent='Lỗi độ sâu trung bình ở 12 góc mới · '+scores[t].join(' → ')+' px'",
    )
)
(dst / "orbit.html").write_text(s)
