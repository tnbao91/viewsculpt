import csv
import json

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from rib54_orbit import encode
from sweep79_blind import fresh
from sweep79_fresh import new as extra
from sweep79_score import Mesh, angles, dst, order, root
from sweep79_verify import new

from viewsculpt.mesh import rotation

tags = order + list(fresh) + list(new) + list(extra)
angles.update({k: v[-1] for k, v in extra.items()})
angles.update({k: v[-1] for k, v in new.items()})
angles.update({k: v[-1] for k, v in fresh.items()})


(dst / "tags.json").write_text(json.dumps(tags))


def meshes(t):
    return [Mesh.load(root / t / "truth.glb")] + [
        Mesh.load(root / t / (k + ".glb")) for k in ("before", "ship")
    ]


def draw(m, yaw, pitch, scale, center):
    theta = np.deg2rad(pitch)
    R = np.array(
        [
            [1, 0, 0],
            [0, np.cos(theta), -np.sin(theta)],
            [0, np.sin(theta), np.cos(theta)],
        ]
    ) @ rotation(yaw)
    z, N = Mesh((m.vertices - center) @ R.T * scale, m.faces).render(0, 640)
    value = (
        56
        + 165 * np.maximum(0, N @ [-0.45, 0.54, 0.71])
        + 25 * np.maximum(0, N[:, :, 2])
    )
    return Image.fromarray(
        np.where(
            np.isfinite(z[:, :, None]),
            value[:, :, None] * [0.92, 0.97, 1],
            [15, 25, 37],
        )
        .clip(0, 255)
        .astype("uint8")
    ).resize((320, 320), Image.Resampling.LANCZOS)


def panel(items, name):
    img = Image.new("RGB", (960, 320 * len(items) + 38), "#0f1925")
    d = ImageDraw.Draw(img)
    for i, k in enumerate(["Reference", "Audit 78.1", "Audit 79.3"]):
        d.text(
            (i * 320 + 12, 5),
            k,
            font=ImageFont.load_default(size=20),
            fill=["#9bdbff", "#ffc873", "#6ff8c7"][i],
        )
    for j, (t, *args) in enumerate(items):
        for i, m in enumerate(meshes(t)):
            img.paste(draw(m, *args), (320 * i, 320 * j + 38))
        if name:
            d.text(
                (10, 320 * j + 40),
                t.removesuffix("-base"),
                font=ImageFont.load_default(size=16),
                fill="#9bdbff",
            )
    img.save(dst / name)


panel([(t, -angles[t] + 61, 24, 0.92, 0) for t in tags[:3]], "compare.png")
panel([(t, -angles[t] + 53, 28, 0.91, 0) for t in tags[3:7]], "holdout.png")
panel([(t, -angles[t] + 44, 19, 0.9, 0) for t in tags[7:13]], "synthetic.png")
panel([(t, -angles[t] + 59, 18, 0.90, 0) for t in fresh], "blind.png")
panel([(t, -angles[t] + 59, 18, 0.9, 0) for t in new], "verify.png")
panel([(t, -angles[t] + 59, 18, 0.9, 0) for t in extra], "fresh.png")
notes = {}
stats = {}
rows = list(csv.DictReader((dst / "summary.csv").open()))
rows.extend(csv.DictReader((dst / "blind-summary.csv").open()))
rows.extend(csv.DictReader((dst / "verify-summary.csv").open()))
rows.extend(csv.DictReader((dst / "fresh-summary.csv").open()))
with (dst / "all.csv").open("w") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
for t in tags:
    a, b = [r for r in rows if r["tag"] == t]
    notes[t] = (
        {
            "strand": "Nối dây",
            "feet": "Ghép chân",
            "both": "Chỉnh độ sâu và ghép chân",
            "rim": "Chỉnh độ sâu",
            "panel": "Dựng lại tấm trên",
            "none": "Giữ nguyên",
        }[b["method"]]
        + " · Số khối "
        + a["parts"]
        + " → "
        + b["parts"]
        + " · Số lỗ xuyên "
        + a["holes"]
        + " → "
        + b["holes"]
    )
    notes[t] += (
        f" · Độ dày {float(a['thickness']):.1f} → {float(b['thickness']):.1f} px · Gốc {float(a['truth']):.1f} px"
    )
    stats[t] = [f"{float(r['depth']):.4f}" for r in (a, b)]
    payload = json.dumps([encode(m) for m in meshes(t)], separators=(",", ":"))
    (dst / f"orbit-{t}.js").write_text(f'loadMeshes("{t}",{payload})')
    im = Image.new("RGB", (960, 192), "#111e2b")
    for i, k in enumerate(["front", "left", "back", "right", "top"]):
        frame = Image.open(root / t / (k + ".png"))
        im.paste(frame, (192 * i, 0), frame.getchannel("A"))
    im.save(dst / (t + "-inputs.png"))
s = (root.parent / "rib54/orbit.html").read_text()
s = (
    s.replace("__TAGS__", json.dumps(tags))
    .replace("AUDIT.54", "AUDIT.79.3")
    .replace("Audit.53", "Audit.78.1")
    .replace("Audit.54", "Audit.79.3")
    .replace("GLB .53", "GLB .78.1")
    .replace("GLB .54", "GLB .79.3")
    .replace("compare.html", "all.csv")
    .replace("So sánh 53 mẫu và bản đồ lỗi", "Tổng hợp 26 ca")
    .replace("shadows.png", "holdout.png")
    .replace("Bóng đổ", "Kiểm tra bổ sung")
)
s = s.replace("t+'.glb'", "'../'+t+'/ship.glb'").replace(
    "t+'-before.glb'", "'../'+t+'/before.glb'"
)
s = (
    s.replace("<details>", '<p id="mae"></p><details>')
    .replace("Năm ảnh đầu vào", "Ảnh đầu vào · Trước, trái, sau, phải, trên")
    .replace(
        "function change(){",
        "const notes="
        + json.dumps(notes)
        + ";const scores="
        + json.dumps(stats)
        + ";function change(){",
    )
    .replace(
        "const t=$('model').value",
        "const t=$('model').value; $('mae').textContent=notes[t]+' · Lỗi độ sâu trung bình ở 12 góc mới · '+scores[t].join(' → ')+' px'",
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
s = (
    s.replace("out vec3 N;", "out vec3 N;out vec3 V;")
    .replace("N=rot(n);", "N=rot(n);V=q;")
    .replace("in vec3 N;", "in vec3 N;in vec3 V;")
    .replace("uniform bool cut;", "uniform bool cut;uniform bool faceted;")
)
s = s.replace(
    "vec3 n=normalize(N);",
    "vec3 n=faceted?normalize(cross(dFdx(V),dFdy(V))):normalize(N);",
).replace('id="reset"', 'id="reset"')
s = s.replace(
    '<button id="reset">',
    '<label><input type="checkbox" id="faceted">Pháp tuyến mặt</label><button id="reset">',
)
s = s.replace(
    "gl.uniform1i(uniform('cut')",
    "gl.uniform1i(uniform('faceted'),$('faceted').checked?1:0);gl.uniform1i(uniform('cut')",
).replace("window.onresize=draw;", "$('faceted').onchange=draw;window.onresize=draw;")
s = s.replace(
    "gl.viewport(stack?",
    """gl.uniform1i(uniform('faceted'),$('faceted').checked?1:0);gl.viewport(stack?""",
).replace("<details>", '<a href="compare.png">So sánh ghế</a><details>')
(dst / "orbit.html").write_text(s)
