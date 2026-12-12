import csv
import json

import numpy as np
from arms72_blind import blind
from arms72_data import Mesh, c, group, root
from PIL import Image, ImageDraw, ImageFont
from rib54_orbit import encode

tags = ["BoomBox-base", *group[:3], "BoomBox-plain", *blind, *group[3:]]
names = c.names
cases_dir = root
source = c.images
dst = root / "release"
(dst / "tags.json").write_text(json.dumps(tags))
rows = []
for t in tags:
    for k in ("standard", "final"):
        rows.append(next(csv.DictReader((root / t / (k + "-score.csv")).open())))
    print(
        t,
        "unchanged"
        if (root / t / "standard.glb").read_bytes()
        == (root / t / "final.glb").read_bytes()
        else "changed",
        json.loads((root / t / "final.json").read_text())["multiview"].get(
            "extremities"
        ),
    )
with (dst / "summary.csv").open("w") as out:
    writer = csv.DictWriter(out, fieldnames=rows[0])
    writer.writeheader()
    writer.writerows(rows)
for subset in (rows[:8], rows[:10], rows[10:18], rows[18:], rows):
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


def panel(group, path, angle):
    n = 222
    im = Image.new("RGB", (n * 4, len(group) * n + 34), "#101b28")
    draw = ImageDraw.Draw(im)
    font = ImageFont.load_default(size=17)
    for i, h in enumerate(["Input", "Reference", "Audit .71", "Audit .72"]):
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
        draw.text((6, y + 2), t.split("-")[0], font=font)
        for i, k in enumerate(["truth", "standard", "final"]):
            m = Mesh.load(a / (k + ".glb"))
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


panel(tags[:4], "compare.png", 39)
panel(blind, "transfer.png", 36)
panel(group[3:], "controls.png", 36)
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
    .replace("AUDIT.54", "AUDIT.72")
    .replace("Audit.53", "Audit.71")
    .replace("Audit.54", "Audit.72")
    .replace("GLB .53", "GLB Audit.71")
    .replace("GLB .54", "GLB .72")
    .replace("compare.html", "summary.csv")
    .replace("So sánh 53 mẫu và bản đồ lỗi", "Kết quả 14 ca")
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
