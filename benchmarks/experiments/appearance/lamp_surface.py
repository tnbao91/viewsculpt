"""Compare displacement filters with the same initial geometry and cameras."""

import sys

import numpy as np
from body_build import verify
from fixtures import photo
from inverse_refine import stages
from lamp import policy
from lamp_data import names, root, truth
from PIL import Image
from transfer_clean import clean
from transfer_review import samples

from viewsculpt import Mesh, prepare
from viewsculpt.metrics import score


def run(tag):
    folder = root / "drift" / tag
    views = prepare({k: folder / (k + ".png") for k in names}, 384, aligned=True)
    start = clean(Mesh.load(folder / "auto/start.glb"), views)[0]
    gt = truth(tag)
    refs = dict(samples(gt))
    images = [photo(*gt.render(-45, 360))]
    for strength in (0, 1.6, 5.0):
        path = (
            folder / "auto" / "edge.glb"
            if not strength
            else folder / f"diffusion-{strength}.glb"
        )
        if not path.exists():
            with policy(True):
                m = next(
                    stages(
                        start,
                        views,
                        pooled=True,
                        grazing=True,
                        edge_weight=550,
                        diffusion=strength,
                    )
                )
            m.save(path)
        m = Mesh.load(path)
        verify(m, None)
        rows = [score(refs[k], r) for k, r in samples(m) if k not in names]
        print(
            "RESULT",
            tag,
            strength,
            *[
                round(np.mean([r[k] for r in rows]), 5)
                for k in ["iou", "depth_mae", "normal_deg", "detail_corr"]
            ],
            flush=True,
        )
        images.append(photo(*m.render(-45, 360)))
    board = Image.new("RGB", (360 * len(images), 360), "#1c222c")
    for i, img in enumerate(images):
        board.paste(img, (360 * i, 0), img)
    board.save(folder / "surface.png")


if __name__ == "__main__":
    for tag in sys.argv[1:]:
        run(tag)
