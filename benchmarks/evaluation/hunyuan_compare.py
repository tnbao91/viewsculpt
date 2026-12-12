"""Score local multiview GLBs with identical Metal cameras and lighting."""

import base64
import csv
import io
import json

import numpy as np
from fixtures import OUT, photo
from PIL import Image
from research_pipeline import SIDES, align

from viewsculpt import Mesh
from viewsculpt.evaluation.metrics import score
from viewsculpt.rendering.metal import renderer

HERE = OUT.parent / "2mv"
DEST = OUT / "da3"
SIZE = 192
SOURCES = ("moge", "da3", "hybrid")
TAGS = ("seal", "otter", "loop", "bowl", "panel")


def aligned_mesh(render, tag):
    raw = Mesh.load(HERE / tag / "raw.glb")
    masks = {
        name: np.asarray(Image.open(DEST / tag / f"{name}.png"))[:, :, 3] > 127
        for name in SIDES
    }
    winner, info = align(raw, masks)
    matches = []
    for name, mask in masks.items():
        found = np.isfinite(render(winner, name)[0])
        matches.append((found & mask).sum() / (found | mask).sum())
    info["input_iou"] = float(np.mean(matches))
    print(tag, info, flush=True)
    (HERE / tag / "alignment.json").write_text(json.dumps(info))
    winner.save(HERE / tag / "2mv.glb")
    return Mesh.load(HERE / tag / "2mv.glb")


def png(im):
    data = io.BytesIO()
    im.save(data, "PNG")
    return (
        '<img src="data:image/png;base64,'
        + base64.b64encode(data.getvalue()).decode()
        + '">'
    )


def main():
    HERE.mkdir(exist_ok=True)
    page = [
        """<!doctype html><html lang="vi"><meta charset="utf-8">
<meta name="viewport" content="width=device-width"><title>ViewSculpt · 2mv</title>
<style>body{font:16px system-ui;background:#edf2f5;color:#123047;max-width:1200px;margin:2em auto}
table{width:100%;border-collapse:collapse;background:white;text-align:center;font-variant-numeric:tabular-nums}
th,td{padding:8px;border-bottom:1px solid #cee0e7}thead{position:sticky;top:0;color:white;background:#16394d}
img{display:block;width:192px;margin:auto}details img{width:128px}summary{cursor:pointer}</style>
<h1>ViewSculpt · So sánh hình học</h1>
<p>Góc 37° được giữ riêng cho cả bốn phương án. Chỉ 2mv chưa thấy ảnh Top.</p>
<p>Mỗi ô ghi IoU (cao hơn tốt hơn), sai số độ sâu tương đối và lệch pháp tuyến (thấp hơn tốt hơn).
Mở bản đồ lỗi để xem vùng thiếu màu cam và vùng thừa màu xanh.</p>"""
    ]
    rows = []
    with renderer(SIZE) as render:
        meshes = {}
        for tag in TAGS:
            meshes[tag] = {"truth": Mesh.load(OUT / tag / "truth.glb")}
            for name in SOURCES:
                meshes[tag][name] = Mesh.load(DEST / tag / f"{name}.glb")
            meshes[tag]["2mv"] = aligned_mesh(render, tag)
        for angle in (37, "top", *SIDES):
            page.append(
                f"<h2>{'37°' if angle == 37 else angle}</h2><table><thead><tr><th>Mẫu<th>Chuẩn<th>MoGe-2 · 5 ảnh<th>DA3 · 5 ảnh<th>Hybrid · 5 ảnh<th>2mv · 4 ảnh</tr></thead>"
            )
            for tag, models in meshes.items():
                page.append(f"<tr><th>{tag}</th>")
                reference = render(models["truth"], angle)
                page.append("<td>" + png(photo(*reference)) + "</td>")
                a = np.isfinite(reference[0])
                for name, mesh in list(models.items())[1:]:
                    pred = render(mesh, angle)
                    s = score(reference, pred)
                    rows.append(dict(tag=tag, source=name, angle=angle, **s))
                    b = np.isfinite(pred[0])
                    mask = np.full((SIZE, SIZE, 3), 248, dtype=np.uint8)
                    mask[a & b] = [196, 207, 216]
                    mask[a & ~b] = [245, 100, 25]
                    mask[b & ~a] = [0, 120, 210]
                    page.append(f"""<td>{png(photo(*pred))}{s["iou"]:.3f} · {s["relative_depth_mae"]:.2f} px · {s["normal_deg"]:.1f}°
                    <details><summary>Bản đồ lỗi</summary>{png(Image.fromarray(mask))}</details></td>""")
                page.append("</tr>")
            page.append("</table>")
    with (HERE / "scores.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = [
        "<h2>Trung bình 5 mẫu ở 37°</h2><table><thead><tr><th>Phương án<th>IoU ↑<th>Sai số độ sâu ↓<th>Lệch pháp tuyến ↓<th>Tương quan chi tiết ↑</tr></thead>"
    ]
    for name, label in zip(
        (*SOURCES, "2mv"), ("MoGe-2", "DA3", "Hybrid", "Hunyuan3D-2mv"), strict=True
    ):
        selected = [r for r in rows if r["angle"] == 37 and r["source"] == name]
        iou, depth, normal, detail = [
            np.mean([r[k] for r in selected]).item()
            for k in ("iou", "relative_depth_mae", "normal_deg", "detail_corr")
        ]
        print(name, len(selected), iou, depth, normal, detail)
        summary.append(
            f"<tr><th>{label}<td>{iou:.4f}<td>{depth:.3f} px<td>{normal:.2f}°<td>{detail:.3f}</tr>"
        )
    summary.append("</table>")
    page[1:1] = summary
    (HERE / "comparison.html").write_text("".join(page) + "</html>")


if __name__ == "__main__":
    main()
