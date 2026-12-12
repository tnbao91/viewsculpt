"""All five input silhouettes, same pixel grid. Pink remains, teal fixed."""

import sys

import numpy as np
from general57 import Mesh, names, root, tags
from general57_fresh import fresh
from general57_panel import show
from PIL import Image, ImageDraw, ImageFont


def masks(group, name):
    im = Image.new("RGB", (192 * 6, 192 * len(group) + 38), "#101b28")
    d = ImageDraw.Draw(im)
    f = ImageFont.load_default(size=15)
    for j, k in enumerate(["Reference", *names]):
        d.text((j * 192 + 8, 9), k, font=f)
    for i, t in enumerate(group):
        y = 38 + 192 * i
        gt, a, b = [
            Mesh.load(root / t / f"{k}.glb") for k in ["truth", "standard", "final"]
        ]
        z, v = gt.render(-43, 192)
        im.paste(
            Image.fromarray(
                np.where(
                    np.isfinite(z)[:, :, None],
                    (58 + 190 * np.maximum(0, v @ [-0.55, 0.41, 0.71]))[:, :, None]
                    * [0.94, 0.98, 1],
                    [16, 27, 40],
                ).astype("uint8")
            ),
            (0, y),
        )
        d.text((4, y), t, font=f)
        for j, k in enumerate(names, 1):
            ref, old, new = [np.isfinite(m.render(k, 192)[0]) for m in (gt, a, b)]
            old ^= ref
            new ^= ref
            arr = np.where(ref[:, :, None], [44, 63, 81], [16, 27, 40])
            arr[old & ~new] = [45, 218, 164]
            arr[old & new] = [255, 174, 60]
            arr[~old & new] = [255, 42, 88]
            im.paste(Image.fromarray(arr.astype("uint8")), (192 * j, y))
            d.text((192 * j + 6, y), f"{old.sum()} > {new.sum()}", font=f)
    im.save(root / "release" / name)


if __name__ == "__main__":
    if "pose" in sys.argv:
        from general57_pose import poses

        group = [t + "-256" for t in poses]
        show([(t, -45) for t in group], "release/pose.png", "final")
        masks(group, "pose-masks.png")
    else:
        show(
            [("bunny", 37), ("horse-up", -45), ("armadillo", 37), ("bowl", 37)],
            "release/compare.png",
            "final",
        )
        show([(t, 37) for t in fresh], "release/transfer.png", "final")
        show([(t, -45) for t in tags + fresh], "release/all.png", "final")
        masks(tags + fresh, "masks.png")
