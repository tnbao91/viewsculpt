"""Measure inner depth and display a real section through the mug's central plane."""

import numpy as np
import trimesh
from body_build import verify
from filter_trial import review
from fixtures import photo
from PIL import Image, ImageDraw, ImageFont
from transfer_review import samples
from warp_batch import out
from warp_build import read
from warp_objects import root

from viewsculpt import Mesh
from viewsculpt.mesh import normals, render, rotation


def board(tag="mug"):
    dest = out.parent / ("new-mug" if tag == "mug" else "final-" + tag)
    prior = dest / next(
        x["path"]
        for x in read(dest / "run.json")["options"]
        if x["accepted"] and not x["path"].startswith("cavity/")
    )
    models = {
        "Target": Mesh.load(root / tag / "truth.glb"),
        "Before cavity": Mesh.load(prior),
        "+ cavity": Mesh.load(dest / "candidate.glb"),
    }
    refs = dict(samples(models["Target"]))
    im = Image.new("RGB", (1080, 710), "#19222f")
    pen = ImageDraw.Draw(im)
    for i, (label, m) in enumerate(models.items()):
        t = trimesh.Trimesh(m.vertices * 96, m.faces, process=False)
        z = m.render("top", 192)[0]
        depth = np.max(z[np.isfinite(z)]) - z[(95, 81) if tag == "mug" else (91, 101)]
        print(
            label,
            verify(m, 0 if tag == "mug" else 2),
            round(depth, 2),
            review(m, refs).round(6),
        )
        p = np.radians(38)
        R = np.array(
            [[1, 0, 0], [0, np.cos(p), -np.sin(p)], [0, np.sin(p), np.cos(p)]]
        ) @ rotation(26)
        rgb = photo(
            *render(m.vertices * 180, m.faces, R, 360, normals(m.vertices, m.faces))
        )
        im.paste(rgb, (360 * i, 28), rgb)
        pen.text(
            (i * 360 + 22, 14),
            label,
            font=ImageFont.load_default(size=21),
            fill="white",
        )
        section = t.section(
            plane_normal=[0, 0, 1], plane_origin=[0, 0, 0.03 if tag == "mug" else -3.97]
        )
        for line in section.discrete:
            pen.line(
                [(i * 360 + 180 + 2 * x, 530 - 2 * y) for x, y, _ in line],
                fill="#86e1d6",
                width=3,
            )
        pen.text(
            (i * 360 + 20, 666),
            f"Depth  {depth:.1f} px",
            font=ImageFont.load_default(size=19),
            fill="white",
        )
    im.save(out.parent / ("section.png" if tag == "mug" else tag + "-section.png"))


if __name__ == "__main__":
    for tag in ("mug", "wide", "tall"):
        board(tag)
