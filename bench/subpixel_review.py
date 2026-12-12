"""Score shifted cutouts, integer or fallback, fractional and clean controls."""

import csv
import json
import sys
from pathlib import Path

import numpy as np
from fixtures import photo
from PIL import Image
from register_gallery import encode
from register_review import (
    Mesh,
    centered,
    errors,
    names,
    out,
    plot,
    samples,
    score,
    truth,
    verify,
)
from subpixel_build import cases, dest


def review(tag):
    raw = "auto" if (dest / f"{tag}-auto.glb").exists() else "raw"
    m = Mesh.load(dest / f"{tag}-{raw}.glb")
    sub = Mesh.load(dest / f"{tag}-subpixel.glb")
    nominal = Mesh.load(
        (out.parent / "arches" if tag == "tortoise" else out) / f"hermite-{tag}.glb"
    )
    truth_mesh = truth(tag)
    for method, obj in [(raw, m), ("subpixel", sub)]:
        print(tag, method, verify(obj, None), flush=True)
    rows = []
    gallery = []
    for suffix, fn in [("", lambda m: m), ("-center", centered)]:
        ref = fn(truth_mesh)
        refs = dict(samples(ref))
        models = {raw: fn(m), "subpixel": fn(sub), "nominal": fn(nominal)}
        chart = {"Reference": ref, raw: models[raw], "Subpixel": models["subpixel"]}
        plot(
            f"subpixel/release/{tag}{suffix}.png",
            chart,
            ["front", "left", "top", 37, -45],
            True,
        )
        pages = {k: [k, encode(photo(*p))] for k, p in refs.items()}
        for key, obj in models.items():
            dist = np.r_[errors(ref, obj), errors(obj, ref)]
            novel = []
            for k, p in samples(obj):
                r = score(refs[k], p)
                a, b = np.isfinite(refs[k][0]), np.isfinite(p[0])
                group = "input" if k in names else "novel"
                row = dict(
                    tag=tag,
                    method=key + suffix,
                    view=k,
                    group=group,
                    missing=int((a & ~b).sum()),
                    extra=int((b & ~a).sum()),
                    **r,
                )
                rows.append(row)
                if group == "novel":
                    novel.append(
                        [
                            r[x]
                            for x in ["iou", "depth_mae", "normal_deg", "detail_corr"]
                        ]
                    )
                if key != "nominal":
                    img = photo(*p)
                    mask = np.array(img)
                    mask[a & ~b] = [255, 104, 117, 255]
                    mask[b & ~a] = [52, 223, 237, 255]
                    pages[k].append([encode(img), encode(Image.fromarray(mask)), row])
            assert len(novel) == 12
            print(
                tag,
                key + suffix,
                np.round(
                    np.r_[np.mean(novel, 0), dist.mean(), np.percentile(dist, 95)], 6
                ),
                flush=True,
            )
        gallery.append(list(pages.values()))
    with (dest / f"{tag}.csv").open("w") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (dest.parent / f"{tag}.txt").write_text(json.dumps(gallery))


if __name__ == "__main__":
    for tag in sys.argv[1:] or cases:
        review(tag)
    if all((dest.parent / f"{tag}.txt").exists() for tag in cases):
        data = {
            tag: json.loads((dest.parent / f"{tag}.txt").read_text()) for tag in cases
        }
        template = Path(__file__).with_name("register_gallery.html").read_text()
        s = (
            template.replace("AUDIT 23", "AUDIT 24")
            .replace(
                "Ảnh lệch làm thay đổi hình khối ra sao?",
                "Dịch dưới một pixel làm thay đổi bề mặt ra sao?",
            )
            .replace("Spot · lệch 2 ảnh", "Spot · ¼ px")
            .replace("Pig · lệch 1 ảnh", "Pig · ½ px")
            .replace("Tortoise · lệch 5 ảnh", "Tortoise · ½ px")
            .replace("tag+'.glb'", "tag+'-subpixel.glb'")
            .replace(
                "'Chưa căn','Tự căn'",
                "row[2][2].method.startsWith('raw')?'Tắt căn vì bị từ chối':'Căn nguyên pixel','Căn dưới pixel'",
            )
            .replace("DATASET", json.dumps(data))
        )
        (dest / "compare.html").write_text(s)
