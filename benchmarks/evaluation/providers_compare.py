"""Compare 2mv replay, Sculta and img2threejs on the same held-out camera."""

import csv
import statistics

from fixtures import OUT, photo
from hunyuan_refine import TAGS, picture, replay
from research_pipeline import SIDES, reconstruct
from research_providers import BACKENDS

from viewsculpt import Mesh
from viewsculpt.evaluation.metrics import score
from viewsculpt.rendering.metal import renderer

DEST = OUT / "providers"


def main():
    DEST.mkdir(exist_ok=True)
    page = [
        """<!doctype html><html lang="vi"><meta charset=utf-8><meta name=viewport content="width=device-width">
<title>ViewSculpt · Ba cách dựng hình</title><style>
body{max-width:1090px;margin:2em auto;font:16px system-ui;color:#183832;background:#f1f5f4}
table{width:100%;text-align:center;background:white;border-collapse:collapse;font-variant-numeric:tabular-nums}
th,td{padding:10px;border-bottom:1px solid #d7e3e0}thead{position:sticky;top:0;background:#164e45;color:white}
img{display:block;width:192px;margin:auto}small{color:#42665e;display:block}</style>
<h1>ViewSculpt · Ba cách dựng hình</h1>
<p>Cùng góc 37° giữ riêng. Mỗi ô ghi IoU ↑, sai số độ sâu tương đối ↓ và số tam giác.</p>
<p>2mv dùng lại mesh seed 42. ViewSculpt thử tối đa 5 bước sửa cho từng phương án. Cả ba được render bằng Metal.</p>"""
    ]
    rows = []
    with renderer(192) as render:
        for top in (False, True):
            count = 4 + int(top)
            page.append(
                f"<h2>{count} góc {'· có dùng Top' if top else '· Top giữ riêng'}</h2><table><thead><tr><th>Mẫu<th>Chuẩn<th>2mv<th>Sculta<th>img2threejs</tr></thead>"
            )
            for tag in TAGS:
                images = {k: OUT / "da3" / tag / f"{k}.png" for k in (*SIDES, "top")}
                ref = render(Mesh.load(OUT / tag / "truth.glb"), 37)
                page.append(f"<tr><th>{tag}<td>{picture(photo(*ref))}")
                for backend in BACKENDS:
                    r = (
                        replay(tag, render, fit_top=top)
                        if backend == "2mv"
                        else reconstruct(images, backend=backend, fit_top=top)
                    )
                    path = r.save(DEST / backend / tag / f"views{count}.glb")
                    mesh = Mesh.load(path)
                    pred = render(mesh, 37)
                    m = score(ref, pred)
                    rows.append(
                        dict(
                            tag=tag,
                            views=count,
                            backend=backend,
                            triangles=len(mesh.faces),
                            **m,
                        )
                    )
                    page.append(
                        f"""<td>{picture(photo(*pred))}{m["iou"]:.2%} · {m["relative_depth_mae"]:.2f} px<small>{len(mesh.faces):,} tam giác</small>"""
                    )
                page.append("</tr>")
                print(count, tag, flush=True)
            page.append("</table>")
            for name in BACKENDS:
                group = [
                    r for r in rows if r["views"] == count and r["backend"] == name
                ]
                print(
                    count,
                    name,
                    [
                        round(statistics.mean(r[key] for r in group), 5)
                        for key in (
                            "iou",
                            "relative_depth_mae",
                            "normal_deg",
                            "triangles",
                        )
                    ],
                    flush=True,
                )
    (DEST / "comparison.html").write_text("".join(page) + "</html>")
    with (DEST / "scores.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
