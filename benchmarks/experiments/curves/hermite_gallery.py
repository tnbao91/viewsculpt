"""Offline paired geometry and per-pixel inspection of the reopened GLBs."""

import base64
import csv
import io
import json
import sys
from pathlib import Path

import numpy as np
from arch_cases import folder
from arch_fixture import model, photo
from freeform import Mesh, reference, samples
from hermite_cases import fixture, out
from PIL import Image

dest = out / "release"
tags = [
    "spot",
    "round",
    "pig",
    "flat",
    "lean",
    "tortoise",
    "beam",
    "beast",
    "stanford-bunny",
]


def build(tag):
    if tag in ("spot", "beast", "stanford-bunny"):
        ref = reference(tag)
    elif tag in ("lean", "flat", "pig"):
        ref = fixture(tag)
    else:
        ref = model(tag)
    old = folder if tag in ("spot", "round", "tortoise", "beam") else out
    current = out if tag == "spot" else old
    models = [
        ref,
        Mesh.load(old / f"arches-{tag}.glb"),
        Mesh.load(current / f"hermite-{tag}.glb"),
    ]
    data = list(csv.DictReader((dest / f"{tag}.csv").open()))
    layers = [dict(samples(m)) for m in models]
    keys = list(layers[0])
    assert keys == [r["angle"] for r in data[:17]] == [r["angle"] for r in data[17:]]
    sheet = Image.new("RGB", (192 * 7, 192 * 17))
    for row, k in enumerate(keys):
        z0, n0 = layers[0][k]
        a = np.isfinite(z0)
        for col, layer in enumerate(layers):
            z, n = layer[k]
            b = np.isfinite(z)
            rgb = np.asarray(photo(z, n))[:, :, :3]
            base = np.where(b[:, :, None], rgb, [21, 29, 39]).astype("uint8")
            sheet.paste(Image.fromarray(base), (col * 192, row * 192))
            if col == 0:
                continue
            err = np.degrees(np.arccos((n * n0).sum(2).clip(-1, 1)))
            heat = np.stack(
                [
                    np.interp(err, [0, 5, 10, 20], c)
                    for c in [[33, 42, 250, 250], [57, 163, 188, 73], [80, 168, 79, 65]]
                ],
                axis=2,
            ).astype("uint8")
            heat[~b] = [21, 29, 39]
            for offset, im in [(2, base), (4, heat)]:
                im[a & ~b] = [255, 94, 173]
                im[b & ~a] = [69, 230, 255]
                sheet.paste(Image.fromarray(im), ((col + offset) * 192, row * 192))
    buffer = io.BytesIO()
    sheet.save(buffer, "PNG")
    payload = dict(rows=data, image=base64.b64encode(buffer.getvalue()).decode())
    (out / f"{tag}-sheet.json").write_text(json.dumps(payload))
    print(tag, len(payload["image"]), flush=True)


if __name__ == "__main__":
    for tag in sys.argv[1:] or tags:
        build(tag)
    if all((out / f"{tag}-sheet.json").exists() for tag in tags):
        data = {
            tag: json.loads((out / f"{tag}-sheet.json").read_text()) for tag in tags
        }
        html = Path(__file__).with_suffix(".html").read_text()
        (dest / "compare.html").write_text(
            html.replace("/*PAYLOAD*/", json.dumps(data))
        )
