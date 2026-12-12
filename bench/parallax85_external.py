"""Compare GLB round trips with held-out views of existing Khronos assets."""

import json
import sys

import light83_run as r
from link78_score import reference, root
from parallax85 import release
from PIL import Image

cases = [
    "SheenChair-base",
    "Lantern-base",
    "Avocado-base",
    "BarramundiFish-base",
    "Corset-base",
    "BoomBox-base",
    "SciFiHelmet-base",
    "FlightHelmet-base",
    "WaterBottle-base",
]
if __name__ == "__main__":
    tag = sys.argv[1]
    model = None
    if tag.startswith("moge"):
        from edge49_batch import install

        install()
        model = "cached"
    out = {}
    for t in sys.argv[2:] or cases:
        if "/" in t:
            label = t.replace("/", "_")
            path = root.parent / t
            gt = r.Mesh.load(path / "truth.glb")
        else:
            label = t.split("-")[0]
            path = root / t
            gt = r.Mesh.load(reference(t))
        inputs = {
            k: path / (k + ".png") for k in ("front", "left", "back", "right", "top")
        }
        res = r.reconstruct(
            inputs, size=192, aligned=True, model=model, color=True, check_surface=True
        )
        m = res.mesh
        glb = r.export(
            r.trimesh.Trimesh(
                m.vertices,
                m.faces,
                vertex_normals=r.normals(m.vertices, m.faces),
                vertex_colors=m.colors,
                process=False,
            ),
            unlit=True,
        )
        if tag in ("verified", "old89", "held89", "new89") and label in (
            "plane89_Ramp",
            "plane89_Tray",
            "frame88_SlimOpen",
            "plane89_Block",
            "frame88_Arch",
        ):
            (release / (label + "-" + tag + ".glb")).write_bytes(glb)
        if tag in ("before", "final") and label in (
            "SheenChair",
            "SheenChairYaw",
            "parallax85_Facet",
        ):
            (release / (label + "-" + tag + ".glb")).write_bytes(glb)
        if tag in ("fresh", "latest", "smooth", "smooth_new") and res.report.get(
            "elliptic", {}
        ).get("layers"):
            (release / (label.removeprefix("parallax85_") + ".glb")).write_bytes(glb)
        obj = r.trimesh.load(
            r.io.BytesIO(glb), file_type="glb", force="mesh", process=False
        )
        m = r.Mesh(obj.vertices.copy(), obj.faces.copy())
        vals = [
            r.score(a, b)
            for (_, a), (_, b) in zip(list(r.samples(gt))[5:], list(r.samples(m))[5:])
        ]
        stats = {
            k: float(r.np.mean([v[k] for v in vals]))
            for k in ("depth_mae", "normal_deg", "iou")
        }
        stats.update(
            conflicts=len(r.conflicts(m.vertices, m.faces)[0]),
            topology=list(map(int, r.topology(m.vertices, m.faces))),
            views=[v["depth_mae"] for v in vals],
        )
        stats["selection"] = {
            k: res.report.get(k)
            for k in (
                "links",
                "fusion",
                "candidate",
                "mode",
                "elliptic",
                "paired_posts",
                "linear_edges",
            )
        }
        out[label] = stats
        (release / (tag + "_external.json")).write_text(json.dumps(out, indent=2))
        print(label, stats["depth_mae"], stats["iou"], stats["topology"], flush=True)
        frame = Image.new("RGB", (4 * 224, 224), "#0f1925")
        inp = Image.open(inputs["front"]).convert("RGBA").resize((224, 224))
        frame.paste(inp, (0, 0), inp)
        a, x = r.draw(gt, 28, 34, 224)
        b, y = r.draw(m, 28, 34, 224)
        for j, pic in enumerate((a, b, r.heat(x, y))):
            frame.paste(pic, ((j + 1) * 224, 0))
        frame.save(release.parent / (label + tag + ".webp"), quality=94)
