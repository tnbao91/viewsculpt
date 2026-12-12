"""Verify wheel contents, compare GLB round trips and inspect the worst directions."""

import json
from pathlib import Path
from zipfile import ZipFile

from link78_score import reference
from PIL import Image, ImageDraw, ImageFont
from round87 import release as d
from solid80_render import Mesh, draw, heat

prior = Path("audit/sections86/release")


def data(folder, tag):
    return json.loads((folder / (tag + "_external.json")).read_text())


old = data(prior, "final") | data(prior, "new")
new = data(d, "final") | data(d, "new")
for a, b in [
    ("baseline", "check"),
    ("held", "after"),
    ("original", "stress"),
    ("control", "validation"),
]:
    old.update(data(d, a))
    new.update(data(d, b))
assert old.keys() == new.keys() and len(new) == 43
with ZipFile(next(d.glob("*.whl"))) as z:
    for p in Path("src/viewsculpt").glob("*.py"):
        assert z.read("viewsculpt/" + p.name) == p.read_bytes()
(d / "scores.json").write_text(json.dumps({"86.1": old, "87.3": new}, indent=2))


def font(n):
    return ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial Bold.ttf", n)


def sheet(rows, file):
    im = Image.new("RGB", (1120, 42 + 258 * len(rows)), "#0f1925")
    pen = ImageDraw.Draw(im)
    for i, t in enumerate(
        ["Reference", "86.1", "87.3", "Error   86.1", "Error   87.3"]
    ):
        pen.text(
            (i * 224 + 16, 8),
            t,
            font=font(21),
            fill=["#98d1ff", "#ffc985", "#6be5ca", "#ffc985", "#6be5ca"][i],
        )
    for j, (text, images) in enumerate(rows):
        y = 42 + j * 258
        pen.rectangle((0, y, 1120, y + 33), "#1c3043")
        pen.text((16, y + 5), text, font=font(17), fill="white")
        for i, img in enumerate(images):
            im.paste(img, (i * 224, y + 34))
    im.save(d / (file + ".png"))


def record(t):
    source = prior.parent if t.startswith("SheenChair") else d.parent
    a, b = ("final", "final")
    for x, y in [
        ("baseline", "check"),
        ("held", "after"),
        ("original", "stress"),
        ("control", "validation"),
    ]:
        if t in data(d, x):
            a, b = x, y

    def tile(folder, tag, i):
        return Image.open(folder / (t + tag + ".webp")).crop(
            (224 * i, 0, 224 * (i + 1), 224)
        )

    return (
        t.split("_")[-1]
        + f"      /      MAE    {old[t]['depth_mae']:.2f}   →   {new[t]['depth_mae']:.2f} px      /      IoU    {old[t]['iou']:.3f}   →   {new[t]['iou']:.3f}",
        [
            tile(source, a, 1),
            tile(source, a, 2),
            tile(d.parent, b, 2),
            tile(source, a, 3),
            tile(d.parent, b, 3),
        ],
    )


sheet(
    [
        record(t)
        for t in (
            "SheenChair",
            "SheenChairYaw",
            "sweep79_Tilt-base",
            "sweep79_Slant-base",
        )
    ],
    "comparison",
)
sheet([record(t) for t in data(d, "validation")], "validation")
sheet([record(t) for t in data(d, "after")], "angles")
sheet([record("round87_" + t) for t in ("Curve", "Print", "Firm")], "controls")
parts = []
for t in ["SheenChair", "SheenChairYaw"]:
    meshes = [Mesh.load(reference(t + "-base"))] + [
        Mesh.load(folder / (t + "-final.glb")) for folder in (prior, d)
    ]
    for yaw, pitch in [(0, 68), (-21, -26), (164, 55)]:
        (a, x), (b, y), (c, z) = [draw(m, yaw, pitch, 224) for m in meshes]
        parts.append(
            (
                f"{t}    /    yaw {yaw}°    pitch {pitch}°",
                [a, b, c, heat(x, y), heat(x, z)],
            )
        )
sheet(parts, "detail")
losses = []
for t, v in new.items():
    a = old[t]
    diff = v["depth_mae"] - a["depth_mae"]
    loss = sum(j > i + 0.001 for i, j in zip(a["views"], v["views"]))
    losses.append(loss)
    if abs(diff) > 0.001 or t in data(d, "validation"):
        print(
            t,
            round(diff, 3),
            round(v["normal_deg"] - a["normal_deg"], 2),
            loss,
            v["topology"],
        )
print(
    "worse views", sum(losses), "conflicts", sum(v["conflicts"] for v in new.values())
)
sheet([record(t) for t in data(d, "stress")], "stress")
# Keep lighting fixed across each three-way comparison.
panels = Image.new("RGB", (1230, 870), "#0f1925")
pen = ImageDraw.Draw(panels)
for i, label in enumerate(("Reference", "86.1", "87.3")):
    pen.text(
        (i * 410 + 22, 10),
        label,
        font=font(25),
        fill=("#98d1ff", "#ffc985", "#6be5ca")[i],
    )
    m = (
        Mesh.load(reference("SheenChair-base"))
        if i == 0
        else Mesh.load((prior if i == 1 else d) / "SheenChair-final.glb")
    )
    for j, (yaw, pitch) in enumerate(((28, 34), (-21, -26))):
        image, _ = draw(m, yaw, pitch, 490)
        panels.paste(image.crop((40, 40, 450, 450)), (410 * i, 50 + 410 * j))
panels.save(d / "before-after.png")
html = """<!doctype html><html lang=vi><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1"><title>ViewSculpt 87.3</title><style>
body{background:#0f1925;color:#ecf5ff;max-width:1120px;margin:28px auto;padding:0 16px;font:16px/1.55 system-ui}a,b{color:#6be5ca}a{margin-right:12px}p{max-width:920px}h1,h2{margin-bottom:8px}button{background:#203346;border:0;border-radius:6px;padding:10px;color:white;font:inherit;cursor:pointer}button[aria-pressed=true]{background:#72dfc4;color:#122332}nav{display:flex;flex-wrap:wrap;gap:6px}img{width:100%;display:block;margin-top:18px}table{font-variant-numeric:tabular-nums;white-space:nowrap;width:100%}td,th{border-bottom:1px solid #314559;text-align:left;padding:6px}div{overflow:auto}
</style><h1>ViewSculpt 87.3 · Hình khối từ năm ảnh</h1>
<p><b>Tựa lưng và đệm đã bớt sọc.</b> Mặt dưới ghế còn bị lấp, độ chính xác thay đổi theo góc xoay. Trong bốn góc mới dùng ánh sáng từ dưới, hai góc cải thiện và hai góc giữ nguyên.</p>
<nav id="modes"></nav><img id="pic" alt="So sánh hình học"><p id="note"></p>
<p>Hồng đánh dấu sai khác đường bao. Cam thể hiện sai số độ sâu, bão hòa ở 12 px. Số liệu phía trên mỗi hàng là trung bình của 12 góc ngoài đầu vào.</p>
<a href="SheenChair-final.glb">Ghế GLB</a><a href="SheenChairYaw-final.glb">Ghế 18° GLB</a><a href="README.md">Phương pháp</a><a href="scores.json">Dữ liệu từng góc</a><a href="local.json">Đo chi tiết</a>
<h2>43 ca · 86.1 → 87.3</h2><p>MAE và sai số pháp tuyến càng nhỏ càng tốt. IoU càng cao càng tốt. Cột cuối đếm số góc có MAE tăng trên 0,001 px. Các biến thể cùng tài sản dùng chung hình học gốc.</p>
<div><table><tr><th>Mẫu<th>MAE (px)<th>IoU<th>Pháp tuyến (°)<th>Góc xấu đi</tr>"""
for t, v in new.items():
    a = old[t]
    cells = "".join(
        f"<td>{a[k]:.3f} → {v[k]:.3f}" for k in ["depth_mae", "iou", "normal_deg"]
    )
    loss = sum(j > i + 0.001 for i, j in zip(a["views"], v["views"]))
    html += f"<tr><td>{t.split('_')[-1]}{cells}<td>{loss}</tr>"
html += """</table></div>
<script>
const modes=[
["before-after","Cận cảnh","Hàng trên cho thấy đệm và lưng ghế. Hàng dưới cho thấy khoảng rỗng dưới khung vẫn bị lấp."],
["comparison","Bốn góc chính","SheenChair, 18°, −15° và 26° với cùng cách chiếu sáng khi so sánh hình khối."],
["validation","Kiểm tra mới","Ánh sáng từ dưới. Góc −8° và 38° chưa được sửa. Góc −29° vẫn có khối dư lớn ở tựa lưng."],
["detail","Mặt trên và đáy","Xem rãnh đệm, mặt dưới và mặt sau."],
["controls","Đệm trơn và in","Curve và Print có cùng hình học. Màu in vẫn ảnh hưởng nhẹ đến hình dạng dựng lại."],
["angles","Đổi hướng sáng","Bốn góc đã dùng để chỉnh 87.2."],
["stress","Mép tựa lưng","Bốn góc đã dùng để chỉnh 87.3. Góc 41° vẫn còn sai số lớn."]];
const bar=document.querySelector('nav');
for(const [file,label,desc] of modes){
 const b=document.createElement('button');b.textContent=label;
 b.onclick=()=>{for(const item of bar.children)item.setAttribute('aria-pressed',item===b);document.querySelector('img').src=file+'.png';document.querySelector('#note').textContent=desc};bar.append(b)
}
bar.firstChild.click()
</script></html>"""
(d / "index.html").write_text(html)
