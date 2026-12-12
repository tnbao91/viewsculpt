import csv
import json

import numpy as np
from match76 import c, cases, root
from match76_extra import extra
from match76_fresh import fresh
from match76_unseen import unseen
from PIL import Image, ImageDraw, ImageFont
from planes73_cases import Mesh, flat
from rib54_orbit import encode

tags = ["Mixed", "Red", "Stack", "Partial", "Shift"] + [
    t
    for t in list(cases) + list(fresh) + list(extra) + list(unseen)
    if t not in ("Mixed", "Red", "Stack", "Partial", "Shift")
]
notes = {}
names = c.names
source = c.images
cases_dir = root
dst = root / "release"
(dst / "tags.json").write_text(json.dumps(tags))


def panel(group, path, angle):
    n = 194
    im = Image.new("RGB", (n * 4, len(group) * n + 34), "#101b28")
    draw = ImageDraw.Draw(im)
    font = ImageFont.load_default(size=17)
    for i, h in enumerate(["Top view", "Reference", "Audit .75", "Audit .76.3"]):
        draw.text(
            (i * n + 8, 6),
            h,
            font=font,
            fill=["white", "#7bcdea", "#ffb357", "#66f3bb"][i],
        )
    for j, t in enumerate(group):
        y = 34 + j * n
        a = root / t
        img = Image.open(a / "top.png").resize((n, n))
        im.paste(img, (0, y), img.getchannel("A"))
        draw.text((6, y + 2), t, font=font)
        for i, k in enumerate(["truth", "standard", "revised"]):
            m = Mesh.load(a / (k + ".glb"))
            if k == "truth":
                m = flat(m)
            tilt = np.deg2rad(28)
            from viewsculpt.mesh import rotation

            R = np.array(
                [
                    [1, 0, 0],
                    [0, np.cos(tilt), -np.sin(tilt)],
                    [0, np.sin(tilt), np.cos(tilt)],
                ]
            ) @ rotation(angle)
            m = Mesh(m.vertices @ R.T, m.faces)
            z, g = Mesh(m.vertices * 0.83, m.faces).render(0, 2 * n)
            lum = (
                55
                + 165 * np.maximum(g @ [-0.57, 0.57, 0.56], 0)
                + 25 * np.clip(g[:, :, 2], 0, 1)
            )
            rgb = np.where(
                np.isfinite(z[..., None]),
                lum[..., None] * [0.94, 0.98, 1],
                [16, 27, 40],
            )
            im.paste(
                Image.fromarray(rgb.astype("uint8")).resize(
                    (n, n), Image.Resampling.LANCZOS
                ),
                ((i + 1) * n, y),
            )
    im.save(dst / path)


panel(["Red", "Mixed", "Triple", "Stack", "Partial", "Elbow"], "compare.png", 48)
panel(["Shift", "Four", "Hidden", "Short", "SameDye", "Blank"], "holdout.png", 55)
stats = {}
for t in tags:
    p = cases_dir / t
    info = json.loads((p / "revised.json").read_text())["sections"]
    notes[t] = (
        "Ghép theo màu"
        if info.get("method") == "pigment"
        else "Ghép theo chiều cao"
        if info["selected"]
        else "Giữ nguyên"
    )
    if info.get("count"):
        notes[t] += f" · {info['count']} cách ghép một–một"
    if t in ("Shift", "Swap", "Four", "Short", "Mixed", "Teeth", "Hidden", "Uniform"):
        x, y = (
            (-44, 10)
            if t in ("Shift", "Swap", "Four")
            else (-42, 8)
            if t in ("Hidden", "Uniform")
            else (0, 10)
        )
        values = []
        for key in ("truth", "standard", "revised"):
            m = Mesh.load(p / (key + ".glb"))
            thickness = (
                m.render("front", 192)[0][95 - y, 96 + x]
                + m.render("back", 192)[0][95 - y, 95 - x]
            )
            values.append(f"{thickness:.2f}")
        notes[t] += (
            " · Khoảng trước–sau (chuẩn / cũ / mới) " + " / ".join(values) + " px"
        )
    stats[t] = [
        f"{float(next(csv.DictReader((p / (k + '-score.csv')).open()))['novel_depth_mae']):.2f}"
        for k in ("standard", "revised")
    ]
    payload = json.dumps(
        [encode(Mesh.load(p / (k + ".glb"))) for k in ("truth", "standard", "revised")],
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
    .replace("AUDIT.54", "AUDIT.76.3")
    .replace("Audit.53", "Audit.75")
    .replace("Audit.54", "Audit.76.3")
    .replace("GLB .53", "GLB gốc")
    .replace("GLB .54", "GLB .76.3")
    .replace("compare.html", "summary.csv")
    .replace("So sánh 53 mẫu và bản đồ lỗi", "Kết quả 29 ca")
    .replace("shadows.png", "holdout.png")
    .replace("Bóng đổ", "Kiểm tra bổ sung")
)
s = s.replace("t+'.glb'", "'../'+t+'/revised.glb'").replace(
    "t+'-before.glb'", "'../'+t+'/standard.glb'"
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
    """gl.uniform1i(uniform('faceted'),j===0||$('faceted').checked?1:0);gl.viewport(stack?""",
).replace("<details>", '<a href="compare.png">Các ca cải thiện</a><details>')
s = s.replace(
    "<details>",
    ' · <a href="options.png">Phương án Shift</a> · <a href="color.png">Màu GLB</a><details>',
)
(dst / "orbit.html").write_text(s)
# Use identical camera transforms for the three meshes consistent with Shift.
s = s.replace('href="options.png"', 'href="options.html"')
(dst / "orbit.html").write_text(s)
payload = [
    encode(Mesh.load(root / "Shift" / k))
    for k in ("revised.glb", "choices/option-001.glb", "choices/option-002.glb")
]
(dst / "choices.js").write_text(
    'loadMeshes("Shift",' + json.dumps(payload, separators=(",", ":")) + ")"
)
s = s.replace(
    "tags.forEach(t=>", 'tags.splice(0,tags.length,"Shift");tags.forEach(t=>'
).replace("'orbit-'+t+'.js'", "'choices.js'")
s = (
    s.replace("Mẫu chuẩn", "Mặc định")
    .replace(">Audit.75<", ">Phương án A<")
    .replace(">Audit.76.3<", ">Phương án B<")
    .replace("j===0||$('faceted')", "$('faceted')")
)
s = s.replace(
    "models.forEach(m=>",
    """$('mae').textContent='Cả ba mô hình đều khớp năm đường viền đầu vào. A và B giả định mỗi thanh ở ảnh trước ghép với đúng một thanh ở ảnh bên.';models.forEach(m=>""",
)
s = s.replace("'../'+t+'/standard.glb'", "'../Shift/choices/option-001.glb'").replace(
    "'../'+t+'/revised.glb'", "'../Shift/choices/option-002.glb'"
)
s = (
    s.replace("GLB gốc", "GLB A")
    .replace("GLB .76.3", "GLB B")
    .replace('href="options.html">Phương án Shift', 'href="orbit.html">Quay lại 29 mẫu')
)
(dst / "options.html").write_text(s)
