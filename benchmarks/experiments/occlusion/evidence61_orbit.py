import csv
import json
import time
from pathlib import Path

from evidence61_cases import root
from evidence61_fresh import cases as fresh_cases
from evidence61_fresh import images as fresh_images
from general57 import Mesh, names
from PIL import Image
from rib54_orbit import encode
from trace59_blind import images as new_images
from trace59_blind import tests
from trace59_run import paths as images
from trace59_run import tags as alltags
from trace60_unseen import images as unseen

dst = root / "release"

first = ["test-horse-up", "test-calf", "test-stool", "test-tripod"]
tags = (
    first
    + ["fresh-" + t for t in fresh_cases]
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
        next(csv.DictReader((p / f"{k}-score.csv").open()))
        for k in ["standard", "final"]
    ]
    stats[t] = [f"{float(r['novel_depth_mae']):.2f}" for r in rows]
    # Reuse only verified identical triples from the .60 offline viewer.
    prev = root.parent / "trace60"
    old = prev / "release" / f"orbit-{t}.js"
    file = dst / old.name
    if (
        old.exists()
        and (prev / t / "prior.glb").read_bytes()
        == (p / "standard.glb").read_bytes()
        == (p / "final.glb").read_bytes()
    ):
        if not file.exists():
            file.symlink_to(Path("../../trace60/release") / old.name)
    else:
        if file.is_symlink():
            file.unlink()
        payload = json.dumps(
            [encode(Mesh.load(p / f"{k}.glb")) for k in ("truth", "standard", "final")],
            separators=(",", ":"),
        )
        (dst / f"orbit-{t}.js").write_text(f'loadMeshes("{t}",{payload})')
    im = Image.new("RGB", (960, 192), "#111e2b")
    for i, k in enumerate(names):
        frame = Image.open(
            (
                fresh_images
                if t.startswith("fresh-")
                else unseen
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
    .replace("AUDIT.54", "AUDIT.61")
    .replace("Audit.53", "Audit.60")
    .replace("Audit.54", "Audit.61")
    .replace("GLB .53", "GLB Audit.60")
    .replace("GLB .54", "GLB .61")
    .replace("compare.html", "native.png")
    .replace("So sánh 53 mẫu và bản đồ lỗi", "Lỗi đường bao 5 hướng")
    .replace("shadows.png", "transfer.png")
    .replace("Bóng đổ", "Sáu ca mới")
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
