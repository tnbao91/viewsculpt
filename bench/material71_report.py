import csv
import json

import numpy as np
from material71_blind import blind
from material71_cases import Mesh, names, objects, root
from material71_cases import images as source
from material71_cases import tags as paired
from material71_panel import show
from PIL import Image
from rib54_orbit import encode

tags = paired[::2] + blind + paired[1::2]
cases_dir = root
dst = root / "release"
(dst / "tags.json").write_text(json.dumps(tags))
rows = []
for t in tags:
    for k in ("standard", "final"):
        rows.append(next(csv.DictReader((root / t / (k + "-score.csv")).open())))
    print(
        t,
        [round(float(r["novel_depth_mae"]), 3) for r in rows[-2:]],
        [round(float(r["novel_normal_deg"]), 3) for r in rows[-2:]],
        json.loads((root / t / "final.json").read_text())["multiview"].get("material"),
    )
with (dst / "summary.csv").open("w") as out:
    writer = csv.DictWriter(out, fieldnames=rows[0])
    writer.writeheader()
    writer.writerows(rows)
for subset in (rows[:10], rows[10:16], rows[16:20], rows[10:20], rows[:20]):
    print(
        np.array(
            [
                [
                    float(r[k])
                    for k in (
                        "input_xor",
                        "novel_xor",
                        "novel_depth_mae",
                        "novel_normal_deg",
                        "novel_iou",
                    )
                ]
                for r in subset
            ]
        )
        .reshape(-1, 2, 5)
        .mean(0)
        .round(4)
    )
show(objects, "final", "compare.png", 210)
show([t[:-5] for t in blind], "final", "transfer.png", 226, plain=False)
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
    .replace("AUDIT.54", "AUDIT.71")
    .replace("Audit.53", "Audit.70")
    .replace("Audit.54", "Audit.71")
    .replace("GLB .53", "GLB Audit.70")
    .replace("GLB .54", "GLB .71")
    .replace("compare.html", "summary.csv")
    .replace("So sánh 53 mẫu và bản đồ lỗi", "Kết quả 15 ca")
    .replace("shadows.png", "transfer.png")
    .replace("Bóng đổ", "Kiểm tra bổ sung")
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
s = s.replace(
    '<button id="reset">',
    '<label><input type="checkbox" id="cut">Mặt cắt</label><button id="reset">',
)
s = s.replace("uniform vec3 sun;", "uniform vec3 sun;uniform bool cut;").replace(
    "void main(){vec3 n=normalize(N);",
    "void main(){if(cut && gl_FragCoord.z<0.5)discard;if(cut && !gl_FrontFacing){frag=vec4(1.,.57,.23,1.);return;}vec3 n=normalize(N);",
)
s = s.replace(
    "gl.clear(gl.COLOR_BUFFER_BIT",
    """gl.uniform1i(uniform('cut'),$('cut').checked?1:0)
 if($('cut').checked)gl.disable(gl.CULL_FACE);else gl.enable(gl.CULL_FACE)
 gl.clear(gl.COLOR_BUFFER_BIT""",
)
s = s.replace(
    "window.onresize=draw;", "$('cut').onchange=draw;window.onresize=draw;"
).replace("$('light').value=-47;", "$('cut').checked=false;$('light').value=-47;")
(dst / "orbit.html").write_text(s)
