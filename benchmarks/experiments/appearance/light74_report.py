import csv
import json

import numpy as np
from light74_cases import c
from light74_metrics import Mesh, dst, face, fresh, holdout, root, settings, tags
from PIL import Image, ImageDraw, ImageFont
from planes73_cases import flat
from rib54_orbit import encode

status = {}
names = c.names
source = c.images
cases_dir = root
(dst / "tags.json").write_text(json.dumps(tags))


def panel(group, path, angle):
    n = 184
    im = Image.new("RGB", (n * 5, len(group) * n + 34), "#101b28")
    draw = ImageDraw.Draw(im)
    font = ImageFont.load_default(size=17)
    for i, h in enumerate(
        ["Light A", "Light B", "Reference", "Audit .73.1", "Audit .74.1"]
    ):
        draw.text(
            (i * n + 8, 6),
            h,
            font=font,
            fill=["white", "white", "#7bcdea", "#ffb357", "#66f3bb"][i],
        )
    for j, t in enumerate(group):
        y = 34 + j * n
        a = root / t
        v, _, enc = settings(t)
        img = Image.open(a / (v + ".png"))
        for i, lum in enumerate(
            [
                img.getchannel("R"),
                img.getchannel("B")
                if enc
                else Image.open(a / "second.png").getchannel("R"),
            ]
        ):
            im.paste(
                lum.convert("RGB").resize((n, n)),
                (n * i, y),
                img.getchannel("A").resize((n, n)),
            )
        draw.text((6, y + 2), t, font=font)
        for i, k in enumerate(["truth", "standard", "revised"]):
            m = flat(face(t, Mesh.load(a / (k + ".glb"))))
            z, g = Mesh(m.vertices * 0.83, m.faces).render(angle, 2 * n)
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
                ((i + 2) * n, y),
            )
    im.save(dst / path)


panel(["Crate", "Paint", "Pocket", "Deep", "NoiseRGB"], "compare.png", 18)
panel(holdout, "holdout.png", 18)
panel(fresh, "fresh.png", 18)
stats = {}
for t in tags:
    p = cases_dir / t
    v, _, enc = settings(t)
    info = json.loads((p / "revised.json").read_text())["shadow"]
    status[t] = (
        v
        + (" · R/B" if enc else " · Hai ảnh")
        + (f" · Khoét {info['depth']:.2f} px" if info["selected"] else " · Giữ nguyên")
    )
    stats[t] = [
        f"{float(next(csv.DictReader((p / (k + '-score.csv')).open()))['novel_depth_mae']):.2f}"
        for k in ("standard", "revised")
    ]
    payload = json.dumps(
        [
            encode(face(t, Mesh.load(p / (k + ".glb"))))
            for k in ("truth", "standard", "revised")
        ],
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
    .replace("AUDIT.54", "AUDIT.74.1")
    .replace("Audit.53", "Audit.73.1")
    .replace("Audit.54", "Audit.74.1")
    .replace("GLB .53", "GLB Audit.73.1")
    .replace("GLB .54", "GLB .74.1")
    .replace("compare.html", "summary.csv")
    .replace("So sánh 53 mẫu và bản đồ lỗi", "Kết quả 24 ca")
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
        "const info="
        + json.dumps(status)
        + ";const scores="
        + json.dumps(stats)
        + ";function change(){",
    )
    .replace(
        "const t=$('model').value",
        "const t=$('model').value; $('mae').textContent=info[t]+' · Lỗi độ sâu trung bình ở 12 góc mới · '+scores[t].join(' → ')+' px'",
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
    '<label><input type="checkbox" id="faceted" checked>Pháp tuyến mặt</label><button id="reset">',
)
s = s.replace(
    "gl.uniform1i(uniform('cut')",
    "gl.uniform1i(uniform('faceted'),$('faceted').checked?1:0);gl.uniform1i(uniform('cut')",
).replace("window.onresize=draw;", "$('faceted').onchange=draw;window.onresize=draw;")
s = s.replace(
    "<details>",
    '<a href="compare.png">Hai nguồn sáng</a> · <a href="fresh.png">5 ca mới</a><details>',
).replace("Ảnh đầu vào", "Ảnh gốc trước khi xoay mô hình")
s = s.replace(".74.1", ".74.2").replace("Pháp tuyến mặt", "Cạnh sắc bên phải")
s = s.replace(
    "gl.viewport(stack?",
    """gl.uniform1i(uniform('faceted'),j===0||(j===2&&$('faceted').checked)?1:0);gl.viewport(stack?""",
)
s = s.replace(
    "$('new').href='../'+t+'/revised.glb'",
    """$('new').href='../'+t+($('faceted').checked?'/flat.glb':'/revised.glb');$('new').textContent=$('faceted').checked?'GLB cạnh sắc':'GLB làm mượt'""",
)
s = s.replace(
    "$('faceted').onchange=draw;",
    """$('faceted').onchange=()=>{const t=$('model').value;$('new').href='../'+t+($('faceted').checked?'/flat.glb':'/revised.glb');$('new').textContent=$('faceted').checked?'GLB cạnh sắc':'GLB làm mượt';draw()};""",
)
(dst / "orbit.html").write_text(s)
