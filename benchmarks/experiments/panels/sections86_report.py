import json
from pathlib import Path
from zipfile import ZipFile

from link78_score import reference
from oblique_audit import angles
from PIL import Image, ImageDraw, ImageFont
from sections86 import release as d
from solid80_render import Mesh, draw, heat
from transfer_review import yaws


def data(k):
    return json.loads((d / (k + "_external.json")).read_text())


old = data("before") | data("old") | data("extra")
new = data("final") | data("new")
assert len(new) == 24 and new.keys() == old.keys()
wheel = next(d.glob("*.whl"))
with ZipFile(wheel) as f:
    for p in Path("src/viewsculpt").glob("*.py"):
        assert f.read("viewsculpt/" + p.name) == p.read_bytes()


def font(n):
    return ImageFont.truetype("/System/Library/Fonts/Supplemental/Arial Bold.ttf", n)


def sheet(rows, file):
    im = Image.new("RGB", (1120, 42 + 258 * len(rows)), "#0f1925")
    pen = ImageDraw.Draw(im)
    for i, t in enumerate(
        ["Reference", "85.3", "86.1", "Error   85.3", "Error   86.1"]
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
    def tile(tag, i):
        return Image.open(d.parent / (t + tag + ".webp")).crop(
            (224 * i, 0, 224 * (i + 1), 224)
        )

    a, b = (
        ("before", "final")
        if t in data("before")
        else ("extra" if t in data("extra") else "old", "new")
    )
    return (
        t.split("_")[-1]
        + f"      /      MAE    {old[t]['depth_mae']:.2f}   →   {new[t]['depth_mae']:.2f} px      /      IoU    {old[t]['iou']:.3f}   →   {new[t]['iou']:.3f}",
        [tile(a, 1), tile(a, 2), tile(b, 2), tile(a, 3), tile(b, 3)],
    )


sheet(
    [
        record(t)
        for t in ("SheenChair", "SheenChairYaw", "parallax85_Facet", "sections86_Stool")
    ],
    "comparison",
)
sheet(
    [record("sections86_" + k) for k in ("V5", "V9", "V11", "Bridge", "Mono")],
    "validation",
)
parts = []
for t in ["SheenChair", "SheenChairYaw"]:
    meshes = [Mesh.load(reference(t + "-base"))] + [
        Mesh.load(d / (t + "-" + tag + ".glb")) for tag in ["before", "final"]
    ]
    for yaw, pitch in [(45, 0), (-21, -26), (164, 55)]:
        (a, x), (b, y), (c, z) = [draw(m, yaw, pitch, 224) for m in meshes]
        parts.append(
            (
                f"{t}    /    yaw {yaw}°    pitch {pitch}°",
                [a, b, c, heat(x, y), heat(x, z)],
            )
        )
sheet(parts, "angles")
html = """<!doctype html><html lang=vi><meta charset=utf-8><meta name=viewport content="width=device-width, initial-scale=1"><title>ViewSculpt 86.1</title>
<style>body{background:#0f1925;color:#e8f2fa;max-width:1120px;margin:30px auto;padding:0 16px;font:16px/1.55 system-ui}a,b{color:#6be5ca}a{margin-right:14px}img{width:100%;display:block}th,td{text-align:left;padding:6px;border-bottom:1px solid #314559}table{font-variant-numeric:tabular-nums;width:100%;white-space:nowrap}div{overflow:auto}h1{margin:0}h2{margin-bottom:4px}p{max-width:920px}</style>
<h1>ViewSculpt 86.1 · Kiểm tra hình khối</h1>
<p><b>Chân ghế bớt nhân đôi, đệm và tựa lưng vẫn sai.</b> Khi xoay đầu vào 18°, bản mới còn tạo khối thừa dưới ghế. Các vết lõm hình thoi trên đệm chưa hiện đúng. Mẫu đa giác cải thiện rõ hơn.</p>
<a href="#angles">Góc khó</a><a href="#fresh">Mẫu kiểm tra</a><a href="#table">Số liệu</a><a href="SheenChair-final.glb">Ghế GLB</a><a href="SheenChairYaw-final.glb">Ghế xoay GLB</a><a href="README.md">Phương pháp</a>
<p>Hồng đánh dấu phần lệch đường bao. Cam càng sáng thì sai số độ sâu càng lớn, bão hòa ở 12 px. Các con số là trung bình 12 góc, hình dưới chụp ở 28° / 34°.</p>
<img src="comparison.png"><h2 id=angles>Nhìn từ dưới và sau ghế</h2>
<p>Ở góc 45°, đếm riêng phần chân trong các hàng 130–156. Ghế thẳng giảm từ 796 xuống 89 pixel thừa, ghế xoay giảm từ 994 xuống 109. Vẫn còn chênh lệch ở mép đệm và khung dưới.</p><img src="angles.png">
<h2 id=fresh>Ba tiết diện mới và hai mẫu đối chứng</h2><p>V5, V9 và V11 dùng chung một biên dạng đứng. Bridge có thanh ngang thật. Mono dùng cùng màu cho đệm và khung, khiến thuật toán thiếu căn cứ để cắt.</p><img src="validation.png">
<h2 id=table>24 ca kiểm tra · 85.3 → 86.1</h2><p>MAE và góc lệch pháp tuyến càng nhỏ càng tốt. IoU càng cao càng tốt. Cột cuối đếm số góc có MAE tăng trên 0,001 px trong 12 góc.</p><div><table><tr><th>Mẫu<th>MAE (px)<th>IoU<th>Pháp tuyến (°)<th>Góc xấu đi</tr>"""
for t, v in new.items():
    a = old[t]
    cells = "".join(
        f"<td>{a[k]:.3f} → {v[k]:.3f}" for k in ["depth_mae", "iou", "normal_deg"]
    )
    loss = sum(j > i + 0.001 for i, j in zip(a["views"], v["views"]))
    print(
        t,
        round(v["depth_mae"] - a["depth_mae"], 3),
        round(v["normal_deg"] - a["normal_deg"], 2),
        loss,
        v["conflicts"],
    )
    html += f"<tr><td>{t.split('_')[-1]}{cells}<td>{loss}</tr>"
(d / "index.html").write_text(html + "</table></div></html>")
print(angles, yaws)
