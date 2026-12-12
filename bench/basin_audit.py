"""Reopen exported GLBs and compare all views to independently rendered targets."""

import csv
import sys

import numpy as np
from band_unseen import dst
from basin_fresh import Mesh, fixture, out, verify
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial.transform import Rotation
from shell_holdout import out as release
from shell_holdout import vessel
from transfer_review import names, samples

from viewsculpt.mesh import render, rotation
from viewsculpt.metrics import score


def test(tag):
    o = vessel(tag) if tag == "vessel" else fixture(tag)
    if tag in ("tripod", "planter"):
        source = dst / f"{tag}.glb"
    elif tag == "vessel":
        source = release / "vessel-before.glb"
    else:
        source = out / f"{tag}-before.glb"
    m = Mesh.load(source)
    b = Mesh.load(release / f"{tag}.glb")
    return compare(tag, o, m, b, release, m)


def compare(tag, o, m, b, release, original):
    np.testing.assert_array_equal(original.faces, b.faces)
    np.testing.assert_array_equal(m.faces, b.faces)
    stats = verify(b, None)
    print(tag, stats)

    def normal(v):
        a, b, c = v[m.faces.T]
        return np.cross(b - a, c - a)

    N = normal(original.vertices)
    ratio = (N * normal(b.vertices)).sum(1) / (N * N).sum(1)
    assert ratio.min() > 0.249
    objects = (o, m, b)
    data = [dict(samples(item)) for item in objects]
    rows = []
    for key, truth in data[0].items():
        za, zb = [val[key][0] for val in data[1:]]
        mask = np.isfinite(za)
        if key in names:
            assert np.array_equal(mask, np.isfinite(zb))
            if key != "top":
                assert abs(za[mask] - zb[mask]).max() < 0.051
        for label, values in zip(("before", "after"), data[1:], strict=True):
            z = values[key][0]
            keep = np.isfinite(truth[0]) & np.isfinite(z)
            rows.append(
                dict(
                    tag=tag,
                    view=key,
                    group="input" if key in names else "novel",
                    stage=label,
                    all_mae=abs(z[keep] - truth[0][keep]).mean(),
                    **score(truth, values[key]),
                )
            )
    with (release / f"{tag}-scores.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    for label in ("before", "after"):
        top = next(r for r in rows if r["view"] == "top" and r["stage"] == label)
        print(
            tag,
            label,
            "top",
            *[round(top[k], 4) for k in ("all_mae", "normal_deg", "detail_corr")],
            "novel",
            np.round(
                np.mean(
                    [
                        [r[k] for k in ("iou", "depth_mae", "normal_deg")]
                        for r in rows
                        if r["group"] == "novel" and r["stage"] == label
                    ],
                    0,
                ),
                5,
            ),
            flush=True,
        )
    return objects, data


def draw(tags, test=test, release=release, before="Before", after="Audit.35"):
    page = Image.new("RGB", (1230, len(tags) * 272 + 64), "#101923")
    dr = ImageDraw.Draw(page)
    font = ImageFont.load_default(size=18)
    for x, title in [
        (14, "Target"),
        (286, before),
        (558, after),
        (828, "Upper surface   /   center row"),
    ]:
        dr.text((x, 12), title, font=font, fill="white")
    colors = ["#70e4d2", "#ff9577", "#d5c0ff"]
    for j, label in enumerate(["Target", before, after]):
        dr.text((828 + j * 124, 36), label, font=font, fill=colors[j])
    for i, tag in enumerate(tags):
        objects, data = test(tag)
        y = i * 272 + 64
        for col, m in enumerate(objects):
            R = Rotation.from_euler("x", 42, degrees=True).as_matrix() @ rotation(28)
            depth, N = render(m.vertices * 167, m.faces, R, 312)
            light = 55 + 194 * np.maximum(0, N @ [-0.46, 0.59, 0.66])
            rgb = np.where(
                np.isfinite(depth)[:, :, None],
                light[:, :, None] * [0.94, 0.98, 1],
                [16, 25, 35],
            )
            page.paste(
                Image.fromarray(rgb.clip(0, 255).astype("uint8")).crop(
                    (20, 20, 292, 292)
                ),
                (272 * col, y),
            )
        dr.text((12, y + 5), tag.upper(), font=font, fill=colors[0])
        mask = np.isfinite(data[0]["top"][0])
        row = int(round(np.where(mask)[0].mean()))
        for tick in range(-30, 61, 15):
            h = y + 166 - 2.4 * tick
            dr.line([(856, h), (1212, h)], fill="#293849")
            dr.text((819, h - 8), str(tick), font=font, fill="#adbdc8")
        for j in (1, 0, 2):
            z = data[j]["top"][0][row]
            pts = [
                (1030 + 2.12 * (x - 95.5), y + 166 - 2.4 * h)
                for x, h in enumerate(z)
                if np.isfinite(h)
            ]
            dr.line(pts, fill=colors[j], width=5 if j == 0 else 2)
        dr.line([(0, y + 270), (1230, y + 270)], fill="#2a3a4c")
    page.save(release / "compare.png")


if __name__ == "__main__":
    draw(sys.argv[1:])
