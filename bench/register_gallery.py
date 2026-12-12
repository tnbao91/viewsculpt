"""Bundle the exported geometry renders so the report works on file://."""

import base64
import csv
import io
import json
from pathlib import Path

import numpy as np
from fixtures import photo
from PIL import Image
from register_review import Mesh, cases, centered, dest, out, root, samples, truth


def encode(img):
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def bundle(tag):
    raw = Mesh.load(out / "shift-pig.glb" if tag == "pig" else root / f"raw-{tag}.glb")
    auto = Mesh.load(dest / f"{tag}.glb")
    ref = truth(tag)
    with (dest / f"{tag}.csv").open() as f:
        stats = {(r["method"], r["view"]): r for r in csv.DictReader(f)}
    modes = []
    for suffix, fn in [("", lambda m: m), ("-center", centered)]:
        rows = []
        refs = dict(samples(fn(ref)))
        outputs = [dict(samples(fn(m))) for m in (raw, auto)]
        for k, pair in refs.items():
            row = [k, encode(photo(*pair))]
            a = np.isfinite(pair[0])
            for method, outputs_for_method in zip(
                ["raw", "auto"], outputs, strict=True
            ):
                p = outputs_for_method[k]
                b = np.isfinite(p[0])
                img = photo(*p)
                mask = np.array(img)
                mask[a & ~b] = [255, 104, 117, 255]
                mask[b & ~a] = [52, 223, 237, 255]
                row.append(
                    [
                        encode(img),
                        encode(Image.fromarray(mask)),
                        stats[method + suffix, k],
                    ]
                )
            rows.append(row)
        modes.append(rows)
    return modes


if __name__ == "__main__":
    dataset = {k: bundle(k) for k in cases}
    (dest / "compare.html").write_text(
        Path(__file__)
        .with_suffix(".html")
        .read_text()
        .replace("DATASET", json.dumps(dataset))
    )
