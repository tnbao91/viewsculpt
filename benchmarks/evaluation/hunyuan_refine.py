"""Replay 2mv outputs without AI and evaluate on untouched views after selection."""

import base64
import csv
import io
import json

import numpy as np
from fixtures import OUT, photo
from PIL import Image
from research_pipeline import SIDES, select_mesh

from viewsculpt import Mesh
from viewsculpt.evaluation.metrics import score
from viewsculpt.rendering.metal import renderer

DEST = OUT / "refinement"
TAGS = ("otter", "seal", "loop", "bowl", "panel")


def replay(tag, render, second=False, *, fit_top=False):
    raw = OUT.parent / "2mv" / tag
    inputs = OUT / "da3" / tag
    masks, colors = {}, {}
    for name in (*SIDES, "top"):
        rgba = np.asarray(Image.open(inputs / f"{name}.png").convert("RGBA"))
        masks[name] = rgba[:, :, 3] >= 128
        colors[name] = rgba[:, :, :3]

    def produce(index):
        path = DEST / tag / "seed43" if index else raw
        return Mesh.load(path / "raw.glb"), json.loads(
            (path / "stats.json").read_text()
        )

    return select_mesh(
        produce,
        render,
        masks,
        colors,
        {},
        seed=42,
        attempts=2 if second else 1,
        steps=5,
        target_mean=1 if second else 0.97,
        target_min=0.95,
        fit_top=fit_top,
    )


def picture(im):
    data = io.BytesIO()
    im.save(data, "PNG")
    return (
        '<img src="data:image/png;base64,'
        + base64.b64encode(data.getvalue()).decode()
        + '">'
    )


def main():
    DEST.mkdir(exist_ok=True)
    rows = []
    html = [
        """<!doctype html><meta charset=utf-8><meta name=viewport content="width=device-width">
<title>ViewSculpt · Đối chiếu hình học</title><style>
body{margin:2em auto;max-width:1120px;background:#f5f7f6;color:#16312d;font:16px system-ui}
table{border-collapse:collapse;background:white;width:100%;text-align:center;font-variant-numeric:tabular-nums}
th,td{padding:.5em;border-bottom:1px solid #cbdad6}thead{position:sticky;top:0;background:#174d45;color:white}
img{display:block;margin:auto;width:180px}h1{letter-spacing:-1px}small{display:block}</style>
<h1>ViewSculpt · Trước và sau tinh chỉnh</h1>
<p>5 mesh gốc cùng seed 42. Chỉ bốn góc bên tham gia sửa. Hai góc dưới đây được giữ riêng để chấm điểm.</p>
<p>Mỗi ô ghi IoU và sai số độ sâu tương đối. Cam là phần thiếu, xanh dương là phần thừa.</p>"""
    ]
    with renderer(192) as render:
        results = {}
        for tag in TAGS:
            result = replay(tag, render)
            result.save(DEST / tag / "refined.glb")
            results[tag] = result
            info = result.report["attempts"][0]
            print(
                tag,
                info["history"][0]["mean_iou"],
                info["quality"]["mean_iou"],
                result.report["stop_reason"],
                flush=True,
            )
        for angle in (37, "top"):
            html.append(
                f"<h2>{'Góc 37°' if angle == 37 else 'Góc trên'}</h2><table><thead><tr><th>Mẫu<th>Chuẩn<th>2mv đã căn<th>Sau khi sửa<th>Lỗi trước<th>Lỗi sau</tr></thead>"
            )
            for tag, result in results.items():
                ref = render(Mesh.load(OUT / tag / "truth.glb"), angle)
                html.append(f"<tr><th>{tag}<td>{picture(photo(*ref))}")
                errors = []
                for kind in ("original", "refined"):
                    mesh = Mesh.load(
                        DEST
                        / tag
                        / (
                            "refined.original.glb"
                            if kind == "original"
                            else "refined.glb"
                        )
                    )
                    pred = render(mesh, angle)
                    s = score(ref, pred)
                    rows.append(dict(tag=tag, angle=angle, kind=kind, **s))
                    html.append(
                        f"""<td>{picture(photo(*pred))}{s["iou"]:.2%} · {s["relative_depth_mae"]:.2f} px"""
                    )
                    a, b = np.isfinite(ref[0]), np.isfinite(pred[0])
                    diff = np.full((*a.shape, 3), 248, dtype=np.uint8)
                    diff[a & b] = [189, 207, 203]
                    diff[a & ~b] = [255, 106, 21]
                    diff[b & ~a] = [24, 100, 215]
                    errors.append(
                        f"<td>{picture(Image.fromarray(diff))}<small>−{(a & ~b).sum()} / +{(b & ~a).sum()} px</small>"
                    )
                html.extend(errors)
                html.append("</tr>")
            html.append("</table>")
        if (DEST / "otter/seed43/stats.json").is_file():
            # Force both seeds for the retry test, separately from the five-case comparison.
            test = replay("otter", render, second=True)
            test.save(DEST / "otter/retry.glb")
            print(
                "retry",
                test.report["selected_seed"],
                [a["quality"]["score"] for a in test.report["attempts"]],
            )
    with (DEST / "scores.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (DEST / "comparison.html").write_text("".join(html))
    for angle in (37, "top"):
        for kind in ("original", "refined"):
            group = [r for r in rows if r["angle"] == angle and r["kind"] == kind]
            print(
                angle,
                kind,
                [
                    round(float(np.mean([r[k] for r in group])), 5)
                    for k in ("iou", "relative_depth_mae", "normal_deg", "detail_corr")
                ],
            )


if __name__ == "__main__":
    main()
