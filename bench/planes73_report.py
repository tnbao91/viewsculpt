import csv
import json

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from planes73_blind import holdout
from planes73_cases import Mesh, c, flat, root
from planes73_cases import tags as initial
from planes73_relief import tags as relief
from planes73_transfer import cases
from rib54_orbit import encode

tags = initial + relief + cases + holdout
names = c.names
source = c.images
cases_dir = root
dst = root / "release"
(dst / "tags.json").write_text(json.dumps(tags))


def panel(group, path, angle):
    n = 222
    im = Image.new("RGB", (n * 4, len(group) * n + 34), "#101b28")
    draw = ImageDraw.Draw(im)
    font = ImageFont.load_default(size=17)
    for i, h in enumerate(["Input", "Reference", "Audit .72", "Audit .73.1"]):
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
            m = flat(Mesh.load(a / (k + ".glb")))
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
                ((i + 1) * n, y),
            )
    im.save(dst / path)


panel(["Stand", "Radio", "Rail", "Cap"], "compare.png", 34)
panel(["Inset", "Raised", "Hollow", "Pocket", "Solid"], "detail.png", 34)
panel(["Round", "Tilt", "Clock"], "controls.png", 34)
panel(cases, "transfer.png", 34)
panel(holdout, "holdout.png", 34)
stats = {}
for t in tags:
    p = cases_dir / t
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
    .replace("AUDIT.54", "AUDIT.73.1")
    .replace("Audit.53", "Audit.72")
    .replace("Audit.54", "Audit.73.1")
    .replace("GLB .53", "GLB Audit.72")
    .replace("GLB .54", "GLB .73.1")
    .replace("compare.html", "revised-summary.csv")
    .replace("So sánh 53 mẫu và bản đồ lỗi", "Kết quả 25 ca")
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
(dst / "orbit.html").write_text(s)
