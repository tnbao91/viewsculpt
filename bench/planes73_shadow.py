"""Calibrated directional shadow experiment on a single rectangular recess."""

import numpy as np
import trimesh as tm
from PIL import Image, ImageDraw, ImageFont
from planes73_cases import Mesh, root
from planes73_metrics import save
from planes73_trial import measure
from scipy import ndimage as nd

from viewsculpt.images import ROT
from viewsculpt.surface import conflicts


def render_shadow(mesh, view, slope):
    z = mesh.render(view, 192)[0]
    mask = np.isfinite(z)
    y, x = np.indices(z.shape)
    dark = np.zeros(mask.shape, bool)
    # March towards the directional light in camera space, nearest depth buffer.
    for i in range(1, 4 * 192):
        h = i * 0.25
        u = np.floor(x + 0.5 + h * slope[0]).astype(int)
        v = np.floor(y + 0.5 + h * slope[1]).astype(int)
        valid = (u >= 0) & (u < 192) & (v >= 0) & (v < 192) & mask
        dark[valid] |= z[v[valid], u[valid]] > z[valid] + h + 1e-5
    return np.where(mask, np.where(dark, 52, 193), 0).astype("u1")


def infer(img, slope):
    fg = img > 0
    dark = fg & (img < np.percentile(img[fg], 95) * 0.55)
    regions, num = nd.label(dark)
    if num != 1:
        return
    ((y, x),) = nd.find_objects(regions)
    a = dark[y, x]
    if not fg[y, x].all() or a.all():
        return
    width, height = a.all(0).sum(), a.all(1).sum()
    if min(width, height) < 1:
        return
    # A hidden floor shadow gives only a lower bound if it covers the opening.
    r, c = np.indices(a.shape)
    expected = ((c >= a.shape[1] - width) if slope[0] > 0 else (c < width)) | (
        (r >= a.shape[0] - height) if slope[1] > 0 else (r < height)
    )
    if not np.array_equal(a, expected):
        return
    spans = np.array([width, height])
    lo = np.max((spans - 0.5) / abs(slope))
    hi = np.min((spans + 0.5) / abs(slope))
    if hi < lo:
        return
    return y, x, lo, hi


def cut(m, view, params):
    rows, cols, lo, hi = params
    depth = (lo + hi) * 0.5
    z = m.render(view, 192)[0]
    rim = np.round(np.median(z[np.isfinite(z)]))
    box = tm.creation.box(
        extents=[cols.stop - cols.start, rows.stop - rows.start, depth + 3]
    )
    box.apply_translation(
        [
            (cols.start + cols.stop) / 2 - 96,
            96 - (rows.start + rows.stop) / 2,
            rim + (3 - depth) / 2,
        ]
    )
    box.vertices = box.vertices @ ROT[view] / 96
    result = tm.boolean.difference(
        [tm.Trimesh(m.vertices, m.faces, process=False), box], engine="manifold"
    )
    x = np.asarray(result.vertices, dtype="f").astype(float)
    assert result.is_volume and not len(conflicts(x, result.faces)[0])
    return Mesh(x, np.array(result.faces))


if __name__ == "__main__":
    rows = []
    dst = root / "release"
    out = Image.new("RGB", (896, 490), "#101b28")
    draw = ImageDraw.Draw(out)
    font = ImageFont.load_default(size=16)
    for i, h in enumerate(
        ["Shadow input", "Reference depth", "Audit .73.1", "Calibrated trial"]
    ):
        draw.text((i * 224 + 10, 8), h, font=font)
    for j, (tag, view) in enumerate(
        [("Crate", "top"), ("Pocket", "front"), ("Closed", "top"), ("Solid", "front")]
    ):
        d = root / tag
        ref = Mesh.load(d / "truth.glb")
        slope = np.array([0.40, -0.25])
        img = render_shadow(ref, view, slope)
        Image.fromarray(img).save(d / "shadow-input.png")
        params = infer(img, slope)
        if params is None:
            print(tag, "abstain", flush=True)
            continue
        m = Mesh.load(d / "revised.glb")
        b = cut(m, view, params)
        b.save(d / "shadow.glb")
        b = Mesh.load(d / "shadow.glb")
        vals = []
        for i, obj in enumerate((None, ref, m, b)):
            if i == 0:
                rgb = np.where(
                    (img > 0)[..., None], img[..., None] * [0.7, 0.93, 1], [16, 27, 40]
                )
            else:
                z = obj.render(view, 192)[0]
                vals.append(z[96, 96])
                rgb = np.where(
                    np.isfinite(z[..., None]),
                    (z[..., None] + 96) * [1.25, 1.5, 1.65],
                    [16, 27, 40],
                )
            out.paste(
                Image.fromarray(rgb.clip(0, 255).astype("uint8")),
                (16 + i * 224, 34 + j * 226),
            )
        draw.text(
            (12, 226 + j * 226),
            f"{tag}     {params[2]:.2f} - {params[3]:.2f} px",
            font=font,
        )
        s = measure(ref, b)
        rows.append(
            dict(
                tag=tag,
                lo=params[2],
                hi=params[3],
                truth=vals[0],
                before=vals[1],
                after=vals[2],
                novel_xor=s[0],
                depth_mae=s[1],
                normal_deg=s[2],
            )
        )
        print(rows[-1], flush=True)
    out.save(dst / "shadow.png")
    save(dst / "shadow.csv", rows)
