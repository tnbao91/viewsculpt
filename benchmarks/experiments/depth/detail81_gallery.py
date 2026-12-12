import json

from detail81_score import Image, Mesh, draw, dst, heat, root
from oblique_audit import angles
from transfer_review import yaws

out = dst / "release"
data = {}
for name in ["metrics", "blind", "fresh", "sealed"]:
    data.update(json.loads((out / (name + ".json")).read_text()))
cams = angles + [(k, 0) for k in yaws]
n = 256
for t in data:
    folder = root / t if (root / t / "truth.glb").is_file() else dst / t
    models = [
        Mesh.load(p)
        for p in [folder / "truth.glb", dst / (t + "old.glb"), dst / (t + "new.glb")]
    ]
    sheet = Image.new("RGB", (n * 5, n * 12))
    for y, (yaw, pitch) in enumerate(cams):
        (a, z), (b, u), (c, v) = [draw(m, yaw, pitch, n) for m in models]
        for i, img in enumerate([a, b, c, heat(z, u), heat(z, v)]):
            sheet.paste(img, (i * n, y * n))
    sheet.save(out / (t + ".webp"), quality=92)
    print(t, flush=True)
(out / "index.html").write_text(
    """<!DOCTYPE html><html lang="vi"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>ViewSculpt · 81.3</title>
<style>body{background:#0f1925;color:#edf4fd;font:16px system-ui;margin:4vw auto;max-width:1280px;padding:0 16px}a,output{color:#88e3db}select,button{font:inherit;padding:6px;margin-right:8px;border-radius:7px}section{display:flex;text-align:center;font-weight:bold;margin-top:22px}section span{flex:1}#panel{overflow:hidden;aspect-ratio:5}img{width:100%;display:block}input{width:36%;vertical-align:middle}small{color:#aec7de}p{line-height:1.6}</style>
<h1>ViewSculpt · 81.3</h1><p>So sánh hình khối ở 12 góc ngoài bộ ảnh đầu vào</p>
<select id="pick" aria-label="Mẫu"></select><input type="range" aria-label="Góc nhìn" min="0" max="11" value="0" id="angle"> <output id="cam"></output>
<section><span>Mẫu chuẩn</span><span>80.2</span><span>81.3</span><span>Sai số 80.2</span><span>Sai số 81.3</span></section>
<div id="panel"><img id="sheet" alt="Hình khối và bản đồ độ sâu"></div>
<output id="stats"></output>
<p><small>Màu cam biểu thị sai số độ sâu từ 12 px trở lên. Màu hồng đánh dấu vùng lệch đường bao. Ảnh dùng vật liệu xám để xem hình khối.</small></p>
<p><a id="old">GLB màu 80.2</a> · <a id="next">GLB màu 81.3</a> · <a href="ink.png">Kiểm tra chữ</a> · <a href="README.md">Báo cáo</a></p>
<script>const data=DATA,cams=CAMS;
const el=id=>document.getElementById(id),pick=el('pick'),angle=el('angle');
for(const key of Object.keys(data))pick.add(new Option(key,key));
function refresh(){
const key=pick.value,i=Number(angle.value),r=data[key];
el('sheet').src=key+'.webp';el('sheet').style.transform='translateY('+(-100*i/12)+'%)';
el('cam').value='Xoay '+cams[i][0]+'° · Nghiêng '+cams[i][1]+'°';
el('stats').value='Sai số độ sâu góc này  '+r.old.angles[i].toFixed(2)+' → '+r.new.angles[i].toFixed(2)+' px  ·  IoU trung bình  '+r.old.iou.toFixed(4)+' → '+r.new.iou.toFixed(4);
el('old').href='../'+key+'old.glb';el('next').href='../'+key+'new.glb'}
pick.onchange=angle.oninput=refresh;refresh()</script></html>""".replace(
        "DATA", json.dumps(data)
    ).replace("CAMS", json.dumps(cams))
)
