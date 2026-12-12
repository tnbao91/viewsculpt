"""Audit reloaded GLBs at every projection and score unseen views separately."""

import csv
import json
from pathlib import Path

import numpy as np
from fixtures import photo
from PIL import Image
from register_gallery import encode
from register_review import errors, names, score
from tube_cases import Mesh, dest, pics, plot, ref, samples, tags, verify


def review(tag):
    original = ref(tag)
    prev = Mesh.load(dest / f"base-{tag}.glb")
    result = Mesh.load(dest / f"cpu-{tag}.glb")
    clay = Mesh.load(dest / f"clay-{tag}.glb")
    equal = all(
        np.array_equal(getattr(result, k), getattr(clay, k))
        for k in ("vertices", "faces")
    )
    print(tag, "Clay=CPU", equal, flush=True)
    if not equal:
        raise ValueError(tag)
    refs = dict(samples(original))
    frames = {k: [k, encode(photo(*pair))] for k, pair in refs.items()}
    rows = []
    for label, m in [("audit.24", prev), ("audit.25", result)]:
        e = verify(m, None)
        d = np.r_[errors(original, m), errors(m, original)]
        novel = []
        for k, pair in samples(m):
            a, b = np.isfinite(refs[k][0]), np.isfinite(pair[0])
            group = "input" if k in names else "novel"
            stats = score(refs[k], pair)
            row = dict(
                tag=tag,
                method=label,
                view=k,
                group=group,
                euler=e["euler"],
                missing=int((a & ~b).sum()),
                extra=int((b & ~a).sum()),
                **stats,
            )
            rows.append(row)
            if group == "novel":
                novel.append(
                    [
                        stats[x]
                        for x in ["iou", "depth_mae", "normal_deg", "detail_corr"]
                    ]
                )
            img = photo(*pair)
            mask = np.array(img)
            mask[a & ~b] = [255, 104, 117, 255]
            mask[b & ~a] = [52, 223, 237, 255]
            frames[k].append([encode(img), encode(Image.fromarray(mask)), row])
        assert len(novel) == 12
        print(
            tag,
            label,
            e,
            np.round(np.r_[np.mean(novel, 0), d.mean(), np.percentile(d, 95)], 6),
            flush=True,
        )
    with (dest / f"{tag}.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    plot(
        f"tubes/release/{tag}.png",
        {"Reference": original, "audit.24": prev, "audit.25": result},
        ["front", "left", "top", 37, -45],
        True,
    )
    return list(frames.values())


if __name__ == "__main__":
    data = {tag: review(tag) for tag in tags}
    folder = dest / "double"
    folder.mkdir(exist_ok=True)
    for k, img in pics(ref("double")).items():
        img.save(folder / f"{k}.png")
    template = (Path(__file__).parent / "../fusion/register_gallery.html").read_text()
    options = "".join(
        f'<option value="{k}">{v}</option>'
        for k, v in [
            ("oval", "Vòng oval"),
            ("double", "Hai vòng nối"),
            ("curl", "Vòng uốn"),
            ("tilt", "Vòng nghiêng"),
            ("edge", "Vòng nhìn ngang"),
            ("wide", "Vòng dày"),
        ]
    )
    s = (
        template[: template.index("<option")]
        + options
        + "</select>"
        + template[template.index('<button id="prev"') :]
    )
    s = (
        s.replace("Căn ảnh trực giao", "Vòng và lỗ xuyên")
        .replace("AUDIT 23", "AUDIT 25")
        .replace(
            "Ảnh lệch làm thay đổi hình khối ra sao?", "Kiểm tra lỗ xuyên ở 17 góc nhìn"
        )
        .replace("Mở GLB đã căn", "Mở GLB audit.25")
        .replace("tag+'.glb'", "'cpu-'+tag+'.glb'")
        .replace("data[tag][el('frame').selectedIndex]", "data[tag]")
        .replace("data.spot[0]", "data.oval")
        .replace("'Chưa căn','Tự căn'", "'audit.24','audit.25'")
        .replace(
            "Hai bản dựng dùng cùng bộ ảnh lệch. Chế độ cùng tâm chỉ tịnh tiến từng mesh khi đánh giá.",
            "Dùng cùng năm ảnh trực giao. Số đường xuyên của từng mesh được kiểm tra riêng trong báo cáo.",
        )
        .replace("DATASET", json.dumps(data))
    )
    (dest / "compare.html").write_text(s)
