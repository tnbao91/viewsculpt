"""Index benchmark families without importing scripts that execute at import time."""

import argparse
import re
from collections import defaultdict
from pathlib import Path

BENCH = Path(__file__).resolve().parents[1] / "benchmarks"
TOPICS = {
    "Bộ chuẩn và báo cáo": "run fixtures evaluate holdout unseen frozen report examples",
    "Đo sai số và kiểm tra kết quả": "audit check compare landmark research hunyuan providers model oblique review section signal transfer",
    "Căn ảnh và kết hợp nhiều góc": "axis clay front fusion general57 inverse lateral occ profile register select subset subpixel try warm warp weighted",
    "Màu, vật liệu và ánh sáng": "albedo77 chroma gamma56 lamp light64 light74 light83 material71 paint pigment relight",
    "Độ sâu và chi tiết bề mặt": "crease depth55 detail detail81 groove inset interior micro normal relief rim rim50 rim82 stereo84 tilt",
    "Lòng vật thể, thành và tay cầm": "basin curve48 grip handle inner69 join45 joint70 meridian patch46 radial66 rings68 shell vessel67 wall well47",
    "Chân, nhánh và vùng bị che": "arch arms72 axis62 body bridge cross65 cues63 evidence61 hidden horse limb limb58 link78 part trace59 trace60 track under",
    "Mặt phẳng, cạnh và vách ngăn": "band caps52 edge edge49 fillet53 frame88 keys51 line match76 nested parallax85 plane plane89 planes73 rib54 sections sections75 sections86",
    "Đường cong, vòng và khối tròn": "curve hermite round87 slit solid80 sweep sweep79 tube",
    "Lưới, tối ưu và sửa hình học": "fair fair44 filter freeform inner island islands lod organic patch polish robust surface topo",
}


def render(paths):
    groups = defaultdict(list)
    for path in sorted(paths):
        groups[path.stem.split("_")[0]].append(path.relative_to(BENCH))
    topics = [key for keys in TOPICS.values() for key in keys.split()]
    if len(topics) != len(set(topics)) or set(topics) != set(groups):
        raise ValueError(
            f"Check duplicate or missing benchmark families: {set(topics) ^ set(groups)}"
        )
    lines = [
        "# Danh mục benchmark",
        "",
        f"{sum(map(len, groups.values()))} script Python thuộc {len(groups)} nhóm. Tạo lại bằng `make catalog`. Các số là mã đợt nghiên cứu lấy từ tên file.",
        "",
        "## Theo đợt nghiên cứu",
        "",
    ]
    rounds = []
    for topic, keys in TOPICS.items():
        for key in keys.split():
            match = re.search(r"(\d+)$", key)
            if match:
                rounds.append((int(match[1]), key, topic))
    lines += [
        f"- {number} · [{key}](#{key}) · {topic}"
        for number, key, topic in sorted(rounds)
    ]
    for topic, keys in TOPICS.items():
        lines += ["", f"## {topic}", ""]
        for key in keys.split():
            lines += [
                f"### {key}",
                "",
                " · ".join(f"[{name.stem}]({name.as_posix()})" for name in groups[key]),
                "",
            ]
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    index = BENCH / "CATALOG.md"
    content = render(
        p
        for p in BENCH.rglob("*.py")
        if p.parent != BENCH and "legacy" not in p.relative_to(BENCH).parts
    )
    if args.check:
        if not index.exists() or index.read_text() != content:
            raise SystemExit("Benchmark index is stale. Run make catalog.")
    else:
        index.write_text(content)
