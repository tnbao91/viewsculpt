import csv
import json

import numpy as np
import trimesh
from general57 import Mesh, names
from PIL import Image, ImageDraw, ImageFont
from rib54_orbit import encode
from rings68_blind import blind
from rings68_cases import images as source
from rings68_cases import known, root, stress

tags = [*stress, *known, *blind]
status = {}
cases_dir = root
dst = root / "release"
(dst / "tags.json").write_text(json.dumps(tags))
modes = ["truth", "standard", "final"]


def depth(m):
    z = m.render("top", 192)[0]
    return float(z.max() - np.median(z[94:98, 94:98]))


rows = []
depths = {}
for t in tags:
    p = root / t
    depths[t] = [depth(Mesh.load(p / (mode + ".glb"))) for mode in modes]
    a, b, c = depths[t]
    report = json.loads((p / "final.json").read_text())["multiview"]
    status[t] = report.get("cavity_depth", {}).get("status", "unassessed")
    if status[t] == "estimated":
        assert abs(report["cavity_depth"]["depth_px"] - c) < 0.05

    s = dict(
        tag=t,
        status=status[t],
        blind=t in blind,
        changed=(p / "standard.glb").read_bytes() != (p / "final.glb").read_bytes(),
        reference=a,
        before=b,
        after=c,
        error_before=abs(a - b),
        error_after=abs(a - c),
    )
    for mode in modes[1:]:
        row = next(csv.DictReader((p / (mode + "-score.csv")).open()))
        assert (
            row["volume"] == "True"
            and all(int(row[k]) == 0 for k in ["pairs", "tiny"])
            and row["parts"] == "1"
        )
        for k in ["input_xor", "novel_xor", "novel_depth_mae", "novel_normal_deg"]:
            s[mode + "_" + k] = float(row[k])
    print(t, s["changed"], np.round([a, b, c], 2), flush=True)
    rows.append(s)

with (dst / "summary.csv").open("w") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
for group in [
    rows[: len(stress)],
    rows[len(stress) : -len(blind)],
    rows[-len(blind) :],
    rows,
]:
    print(len(group), sum(x["changed"] for x in group))
    for k in [
        "error_before",
        "error_after",
        "standard_novel_depth_mae",
        "final_novel_depth_mae",
        "standard_novel_normal_deg",
        "final_novel_normal_deg",
        "standard_novel_xor",
        "final_novel_xor",
    ]:
        print(k, round(np.mean([s[k] for s in group]), 4))
for k, p in source("flat-deep").items():
    assert p.read_bytes() == source("flat-short")[k].read_bytes()
assert (root / "flat-deep/final.glb").read_bytes() == (
    root / "flat-short/final.glb"
).read_bytes()


def section(group, file):
    im = Image.new("RGB", (875, 52 + len(group) * 184), "#101b28")
    draw = ImageDraw.Draw(im)
    font = ImageFont.load_default(size=17)
    for j, txt in enumerate(["Top input", "Reference", ".67", ".68"]):
        draw.text((130 + 200 * j, 22), txt, font=font, anchor="mm")
    for i, t in enumerate(group):
        y = 52 + 184 * i
        top = Image.open(source(t)["top"])
        top = top.crop(top.getbbox()).resize((106, 106))
        im.paste(top, (77, y + 17), top.getchannel("A"))
        draw.text((130, y + 149), t, font=font, anchor="mm")
        for j, mode in enumerate(modes):
            m = Mesh.load(root / t / (mode + ".glb"))
            obj = trimesh.Trimesh(m.vertices, m.faces, process=False)
            sec = obj.section([0, 0, 1], [0, 0, 0])
            x = 330 + 200 * j
            color = ["#64ddbf", "#ffae77", "#bda7ff"][j]
            for curve in sec.discrete:
                draw.polygon(
                    [(x + a * 82, y + 70 - b * 82) for a, b, c in curve], fill=color
                )
            draw.text(
                (x, y + 154),
                f"{depths[t][j]:.1f} px",
                font=font,
                anchor="mm",
                fill=color,
            )
        draw.line((25, y + 180, 850, y + 180), fill="#253345")
    im.save(dst / file)


section(
    ["fresh-long-rings", "fresh-low-rings", "edge123", "near-rim45", "inner123"],
    "compare.png",
)
section(list(blind), "transfer.png")
section(
    ["flat-cone", "flat-bowl", "flat-ink", "flat-deep", "flat-short"], "ambiguous.png"
)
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
    .replace("AUDIT.54", "AUDIT.68")
    .replace("Audit.53", "Audit.67")
    .replace("Audit.54", "Audit.68")
    .replace("GLB .53", "GLB Audit.67")
    .replace("GLB .54", "GLB .68")
    .replace("compare.html", "summary.csv")
    .replace("So sánh 53 mẫu và bản đồ lỗi", "Kết quả 38 ca")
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
        "const floors="
        + json.dumps(depths)
        + ";const scores="
        + json.dumps(stats)
        + ";function change(){",
    )
    .replace(
        "const t=$('model').value",
        "const t=$('model').value; $('mae').textContent='Lỗi độ sâu trung bình ở 12 góc mới · '+scores[t].join(' → ')+' px · Độ sâu lòng (chuẩn, .67, .68) · '+floors[t].map(x=>x.toFixed(1)).join(', ')+' px'",
    )
)
s = s.replace(
    '<button id="reset">',
    '<label><input type="checkbox" id="cut" checked>Cắt ngang màn hình</label><button id="reset">',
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
s = s.replace(
    "const floors=", "const certainty=" + json.dumps(status) + ";const floors="
)
s = s.replace(
    "models.forEach(m=>{gl.deleteVertexArray",
    """$('notice').textContent=certainty[t]==='estimated'?'Độ sâu ước lượng từ mô hình ánh sáng.':'Chưa xác định được độ sâu. Hình xuất ra có thể lấp kín lòng vật thể.'
 $('notice').style.color=certainty[t]==='estimated'?'#92d7cb':'#ffaf77'
 models.forEach(m=>{gl.deleteVertexArray""",
).replace('<p id="mae">', '<p id="notice"></p><p id="mae">')
s = s.replace("Cắt ngang màn hình", "Mặt cắt").replace(
    "Kiểm tra hình khối</h1>", "Kiểm tra hình khối và lòng vật thể</h1>"
)
(dst / "orbit.html").write_text(s)
