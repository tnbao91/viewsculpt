import csv
import json

import numpy as np
from fixtures import OUT, N, photo
from PIL import Image, ImageDraw

from viewsculpt import Mesh

REPORTS = OUT.parent / "reports"
REPORTS.mkdir(parents=True, exist_ok=True)

tags = ["seal", "panel", "loop", "bowl", "otter"]
labels = ["Recessed disc", "Relief panel", "Fluted ring", "Bowl", "Otter"]
keys = ["base", "cpu", "one", "three"]
stats = {}
rows = []
for tag in tags:
    stats[tag] = {}
    for key in keys:
        s = json.loads((OUT / tag / f"{key}-metrics.json").read_text())
        stats[tag][key] = s
        for a in ["front", "left", "back", "37"]:
            rows.append(dict(asset=tag, variant=key, angle=a, **s[a]))
with (REPORTS / "measurements.csv").open("w", newline="") as file:
    w = csv.DictWriter(file, fieldnames=rows[0].keys())
    w.writeheader()
    w.writerows(rows)
report = [
    "# ViewSculpt · Kết quả benchmark",
    "",
    "Mỗi ô là trung bình không trọng số trên 5 vật thể ở độ phân giải 192 × 192. MAE Z đo độ lệch tuyệt đối trên vùng giao sau khi bỏ hai pixel biên. MAE tương đối trừ trung vị chênh lệch Z của từng góc. Đơn vị Z tương ứng một pixel chiếu trực giao.",
    "",
]
for a in ["front", "37"]:
    report += [
        "## " + ("Mặt trước" if a == "front" else "37° ngoài đầu vào"),
        "",
        "| Phương án | IoU | MAE Z | MAE tương đối | Góc normal | Tương quan chi tiết |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for k, name in zip(
        keys, ["Khối từ mask", "CPU một ảnh", "MoGe một ảnh", "MoGe ba ảnh"]
    ):

        def mean(metric):
            return np.mean([stats[t][k][a][metric] for t in tags])

        report.append(
            f"| {name} | {mean('iou'):.2%} | {mean('depth_mae'):.2f} | {mean('relative_depth_mae'):.2f} | {mean('normal_deg'):.2f}° | {mean('detail_corr'):.3f} |"
        )
    report += [""]
report += [
    "## Kích thước chi tiết theo Z",
    "",
    "| Chi tiết | Mesh gốc | Một ảnh | Ba ảnh |",
    "|---|---:|---:|---:|",
]
panel = json.loads((OUT / "panel/features.json").read_text())
for key, title in [
    ("pocket", "Hốc đĩa"),
    ("groove", "Rãnh đĩa"),
    ("pit", "Hốc trên tấm nổi"),
    ("seam", "Rãnh uốn cong"),
    ("bump", "Nút nổi"),
]:

    def measure(k):
        if key in ["pocket", "groove"]:
            return stats["seal"]["one" if k == "truth" else k]["depth_features"][
                "truth" if k == "truth" else "model"
            ][key]
        return panel[k][key]

    report.append(
        "| "
        + title
        + " | "
        + " | ".join(f"{measure(v):.2f}" for v in ["truth", "one", "three"])
        + " |"
    )
report += [
    "",
    "Các vùng đo định nghĩa trong benchmarks/evaluation/evaluate.py và benchmarks/fixtures/unseen.py. Chi tiết đo trên độ sâu render của GLB, không lấy từ màu. Tương quan chi tiết là Pearson trên độ sâu trừ bản làm mờ Gaussian với sigma 2 px. Bảng measurements.csv có kết quả cho từng vật thể và góc.",
    "",
    "Các mẫu dùng để phát triển và điều chỉnh thuật toán. Ảnh 37° không được đưa vào hàm dựng, nhưng nhóm phát triển đã xem kết quả góc này. Đây không phải tập kiểm định độc lập hay ước lượng sai số trên ảnh chụp bất kỳ.",
    "",
    "![Đối chiếu](comparison.png)",
]
(REPORTS / "report.md").write_text("\n".join(report))
canvas = Image.new("RGB", (1280, 1120), "#eef2f5")
d = ImageDraw.Draw(canvas)
d.text((24, 18), "ViewSculpt   /   Geometry benchmark", font_size=26, fill="#203248")
for j, name in enumerate(["Truth", "1 view", "3 views", "Truth", "1 view", "3 views"]):
    x = 92 + j * 194 + 28 * (j // 3)
    d.text((x + 38, 79), name, font_size=17, fill="#325062")
for j, text in enumerate(["FRONT", "37°  /  NOT PROVIDED TO MODEL"]):
    d.text((146 + j * 610, 54), text, font_size=15, fill="#057773")
for i, t in enumerate(tags):
    y = 104 + i * 202
    d.text((10, y + 82), labels[i].replace(" ", "\n"), font_size=15, fill="#324661")
    for j, k in enumerate(
        ["front", "one-front", "three-front", "37", "one-37", "three-37"]
    ):
        key = k.split("-")[0] if "-" in k else "truth"
        im = photo(
            *Mesh.load(OUT / t / (key + ".glb")).render(37 if j > 2 else "front", N)
        )
        x = 92 + j * 194 + 28 * (j // 3)
        d.rectangle((x, y, x + 191, y + 191), fill="white")
        canvas.paste(im, (x, y), im.getchannel("A"))
canvas.save(REPORTS / "comparison.png")
