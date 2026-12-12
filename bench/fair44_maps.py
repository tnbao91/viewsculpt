"""Inspect signed relief."""

import numpy as np
from fair44_region import Mesh, levels, model, setup, tags
from fair44_region import dst as out
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial.transform import Rotation

from viewsculpt.mesh import normals, render, rotation


def draw(filename="compare.png", tags=tags, angle_error=False):
    W, H = 220, 220
    page = Image.new("RGB", (W * 5, len(tags) * H + 58), "#101923")
    dr = ImageDraw.Draw(page)
    font = ImageFont.load_default(size=16)
    for j, label in enumerate(
        ["Target", "Audit.43", "Audit.44", "Error  /  43", "Error  /  44"]
    ):
        dr.text((9 + j * W, 9), label, font=font, fill="white")
    dr.text(
        (9, 32),
        "Normal error   /   gold at 12 degrees     ·     pink missing     ·     cyan excess"
        if angle_error
        else "Depth error   /   gold at 2 px     ·     pink missing     ·     cyan excess",
        font=font,
        fill="#b7cad7",
    )
    for i, tag in enumerate(tags):
        cx, cz, angle, r = setup(tag)
        center = np.array([cx, levels.get(tag, 0) / 96, cz])
        view = 54 if tag in ("groove", "ridge") else 66
        R = Rotation.from_euler("x", -7, degrees=True).as_matrix() @ rotation(
            view - angle
        )
        y = 58 + i * H
        for j, m in enumerate(
            [
                model(tag),
                Mesh.load(out / f"{tag}-before.glb"),
                Mesh.load(out / f"{tag}.glb"),
            ]
        ):
            v = (m.vertices - center) @ R.T
            v[:, 0] -= r * np.cos(np.deg2rad(view))
            d, N = render(v * 310, m.faces, np.eye(3), H)

            fg = np.isfinite(d)
            light = 56 + 188 * np.maximum(0, N @ [-0.51, 0.58, 0.63])
            img = np.where(
                fg[:, :, None], light[:, :, None] * [0.91, 0.98, 1], [16, 25, 35]
            )
            page.paste(Image.fromarray(img.astype("uint8")), (j * W, y))
            if j == 0:
                ref, mask, ref_normal = d, fg, N
                continue
            keep = mask & fg
            heat = np.full((H, W, 3), [16, 25, 35], dtype="uint8")
            if angle_error:
                err = (
                    np.degrees(
                        np.arccos(np.clip((ref_normal[keep] * N[keep]).sum(1), -1, 1))
                    )
                    / 12
                )
            else:
                err = abs(ref[keep] - d[keep]) * 96 / 310 / 2
            heat[keep] = np.minimum(1, err[:, None]) * [255, 176, 52]
            heat[mask & ~fg] = [255, 61, 111]
            heat[fg & ~mask] = [21, 209, 238]
            page.paste(Image.fromarray(heat), ((j + 2) * W, y))
        dr.rectangle((1, y, 94, y + 23), fill="#101923")
        dr.text((7, y + 3), tag.upper(), font=font, fill="#73dfcd")
        dr.line([(0, y + H - 1), (5 * W, y + H - 1)], fill="#485567")
    page.save(out / filename)


def frames(tag):
    objs = [
        model(tag),
        Mesh.load(out / f"{tag}-before.glb"),
        Mesh.load(out / f"{tag}.glb"),
    ]
    yaw = (54 if tag in ("groove", "ridge") else 66) - setup(tag)[2]
    size = 320
    page = Image.new("RGB", (size * 3, 19 * size))
    for j, m in enumerate(objs):
        N = normals(m.vertices, m.faces)
        for i in range(19):
            R = Rotation.from_euler("x", 5 * i, degrees=True).as_matrix() @ rotation(
                yaw
            )
            z, G = render(m.vertices * size / 2, m.faces, R, size, N)
            lum = 54 + 197 * np.maximum(0, G @ [-0.53, 0.56, 0.636])
            tile = np.where(
                np.isfinite(z)[:, :, None],
                lum[:, :, None] * [0.94, 0.97, 1],
                [17, 25, 35],
            )
            page.paste(
                Image.fromarray(tile.clip(0, 255).astype("uint8")), (j * size, i * size)
            )
    page.save(out / f"{tag}.webp", lossless=True, method=2)


if __name__ == "__main__":
    draw()
    draw("normals.png", ["lean", "slot", "ridge", "groove", "arc", "hook"], True)
    for tag in tags:
        frames(tag)
