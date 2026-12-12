"""Self-contained local comparison of the exact exported meshes."""

import csv
import json
import time

from general57 import Mesh, names
from PIL import Image
from rib54_orbit import encode
from trace59_blind import images as new_images
from trace59_blind import tests
from trace59_run import paths as images
from trace59_run import tags as alltags
from trace60_run import out as root
from trace60_unseen import cases
from trace60_unseen import images as unseen

dst = root / "release"

first = ["new-horse-up", "new-stool"]
tags = (
    first
    + ["test-" + t for t in cases]
    + ["blind-" + t for t in tests]
    + [t for t in alltags if t not in first]
)
stats = {}
for t in tags:
    p = root / t
    end = time.time() + 180
    while not (p / "final-score.csv").exists():
        if time.time() > end:
            raise TimeoutError(t)
        time.sleep(1)
    rows = [
        next(csv.DictReader((p / f"{k}-score.csv").open())) for k in ["prior", "final"]
    ]
    stats[t] = [f"{float(r['novel_depth_mae']):.2f}" for r in rows]
    payload = json.dumps(
        [encode(Mesh.load(p / f"{k}.glb")) for k in ("truth", "prior", "final")],
        separators=(",", ":"),
    )
    (dst / f"orbit-{t}.js").write_text(f'loadMeshes("{t}",{payload})')
    im = Image.new("RGB", (960, 192), "#111e2b")
    for i, k in enumerate(names):
        frame = Image.open(
            (
                unseen
                if t.startswith("test-")
                else new_images
                if t.startswith("blind-")
                else images
            )(t)[k]
        ).resize((192, 192), Image.Resampling.LANCZOS)
        im.paste(frame, (i * 192, 0), frame.getchannel("A"))
    im.save(dst / f"{t}-inputs.png")
    print(t, flush=True)
s = (root.parent / "rib54/orbit.html").read_text()
s = (
    s.replace("__TAGS__", json.dumps(tags))
    .replace("AUDIT.54", "AUDIT.60")
    .replace("Audit.53", "Audit.58")
    .replace("Audit.54", "Audit.60")
    .replace("GLB .53", "GLB Audit.58")
    .replace("GLB .54", "GLB .60")
    .replace("compare.html", "native.png")
    .replace("So sánh 53 mẫu và bản đồ lỗi", "Lỗi đường bao 5 hướng")
    .replace("shadows.png", "transfer.png")
    .replace("Bóng đổ", "Năm ca mở rộng")
)
s = s.replace("t+'.glb'", "'../'+t+'/final.glb'").replace(
    "t+'-before.glb'", "'../'+t+'/prior.glb'"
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
