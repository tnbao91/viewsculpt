import csv
import json

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from planes73_cases import Mesh, flat
from rib54_orbit import encode
from sections75 import c, fresh, original, root

tags = (
    ["Clock", "Rack", "Bracket"]
    + fresh
    + [t for t in original if t not in ("Clock", "Rack", "Bracket")]
)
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
    for i, h in enumerate(["Input", "Reference", "Baseline", "Audit .75"]):
        draw.text(
            (i * n + 8, 6),
            h,
            font=font,
            fill=["white", "#7bcdea", "#ffb357", "#66f3bb"][i],
        )
    for j, t in enumerate(group):
        y = 34 + j * n
        a = root / t
        img = Image.open(a / "front.png").resize((n, n))
        im.paste(img, (0, y), img.getchannel("A"))
        draw.text((6, y + 2), t, font=font)
        for i, k in enumerate(["truth", "standard", "revised"]):
            m = Mesh.load(a / (k + ".glb"))
            if k == "truth":
                m = flat(m)
            tilt = np.deg2rad(15)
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


panel(["Clock", "Rack", "Bracket", "Wheel", "Dial", "Cut"], "compare.png", 42)
panel(["Teeth", "Short", "Shift", "Stripe", "Tower"], "holdout.png", 60)
stats = {}
for t in tags:
    p = cases_dir / t
    info = json.loads((p / "revised.json").read_text())["sections"]
    notes[t] = ("Dựng theo lát cắt" if info["selected"] else "Giữ nguyên") + (
        " · Giả định cùng chiều sâu" if info.get("shared_span") else ""
    )
    if t in ["Clock", "Dial", "Teeth", "Short", "Shift"]:
        x, y = {
            "Clock": (0, 52),
            "Dial": (9, 55),
            "Teeth": (0, 10),
            "Short": (0, 10),
            "Shift": (-44, 10),
        }[t]
        values = []
        for key in ("truth", "standard", "revised"):
            m = Mesh.load(p / (key + ".glb"))
            thickness = (
                m.render("front", 192)[0][95 - y, 96 + x]
                + m.render("back", 192)[0][95 - y, 95 - x]
            )
            values.append(f"{thickness:.2f}")
        notes[t] += (
            " · Bề dày tại điểm đo (chuẩn / cũ / mới) " + " / ".join(values) + " px"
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
    .replace("AUDIT.54", "AUDIT.75")
    .replace("Audit.53", "Bản trước")
    .replace("Audit.54", "Audit.75")
    .replace("GLB .53", "GLB gốc")
    .replace("GLB .54", "GLB .75")
    .replace("compare.html", "summary.csv")
    .replace("So sánh 53 mẫu và bản đồ lỗi", "Kết quả 33 ca")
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
).replace("<details>", '<a href="compare.png">6 ca thay đổi</a><details>')
(dst / "orbit.html").write_text(s)
