"""Single-light, two-light and color-encoded depth cues for five views."""

import sys
from pathlib import Path

from planes73_cases import Image, Mesh, box, c, np, tm
from planes73_shadow import render_shadow

root = Path("audit/light74")
c.root = root
slope = np.array([0.4, -0.25])
cases = {
    "Crate": "top",
    "Pocket": "front",
    "Paint": "top",
    "Solid": "front",
    "Dark": "top",
    "Deep": "left",
    "Noise": "front",
}
coded = ["Crate", "Pocket", "Paint", "Dark", "Deep", "Noise"]
group = list(cases) + [k + "RGB" for k in coded]


def well(name, extent, opening, depth, center=(0, 0, 0)):
    from viewsculpt.images import ROT

    m = box(extent, center)
    cut = box(
        [*opening, depth + 3], np.array(center) + [0, 0, (extent[2] - depth + 3) / 2]
    )
    obj = tm.boolean.difference([m, cut], engine="manifold")
    return Mesh(obj.vertices @ ROT[name] / 96, obj.faces)


def write(t, m, view, slope, paint=False, noise=False, encoded=False):
    d = root / t
    d.mkdir(exist_ok=True)
    m.save(d / "truth.glb")
    rng = np.random.default_rng(781)
    for k in c.names:
        mask = np.isfinite(m.render(k, 192)[0])
        rgb = mask[..., None] * np.array([181, 181, 181])
        if k == view:
            src = Mesh.load(root.parent / "planes73/Crate/truth.glb") if paint else m
            a = render_shadow(src, k, slope) < 100
            b = render_shadow(src, k, -slope) < 100 if not paint else a

            def shade(shadow):
                # Dark paint is fixed in object coordinates.
                if t.startswith("Dark"):
                    shadow = shadow.copy()
                    shadow[44:66, 62:99] = True
                return np.where(shadow, 52, 193)

            def rgba(col):
                if noise:
                    from scipy.ndimage import gaussian_filter

                    col = gaussian_filter(
                        col.astype(float), (0.52, 0.52, 0)
                    ) + rng.normal(0, 3, col.shape)
                return Image.fromarray(
                    np.dstack([col.clip(0, 255), 255 * mask]).astype("uint8")
                )

            rgb = (
                np.stack([shade(a), np.full_like(a, 175, dtype="u1"), shade(b)], 2)
                if encoded
                else np.repeat(shade(a)[..., None], 3, axis=2)
            )
            if encoded and paint:
                rgb[a] = 52
            rgba(np.repeat(shade(b)[..., None], 3, axis=2)).save(d / "second.png")
            rgba(rgb).save(d / (k + ".png"))
        else:
            Image.fromarray(np.dstack([rgb, 255 * mask]).astype("uint8")).save(
                d / (k + ".png")
            )


def build():
    for t in group:
        k = t.removesuffix("RGB")
        v = cases[k]
        if k == "Deep":
            m = well(v, [122, 94, 100], [78, 68], 43)
        elif k == "Noise":
            m = well(v, [132, 106, 85], [68, 52], 28)
        else:
            m = Mesh.load(
                root.parent
                / "planes73"
                / dict(Paint="Closed", Dark="Crate").get(k, k)
                / "truth.glb"
            )
        write(t, m, v, slope, k == "Paint", k == "Noise", t.endswith("RGB"))
    print("ready", flush=True)
    c.cache(group)


if __name__ == "__main__":
    if sys.argv[1] == "build":
        build()
    else:
        c.run(sys.argv[1], sys.argv[2:] or group)
