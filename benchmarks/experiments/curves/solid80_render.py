import json
import os

from oblique_audit import angles as tilted
from PIL import Image, ImageDraw, ImageFont
from solid80_score import Mesh, alltags, angles, dst, np, paths
from transfer_review import yaws

from viewsculpt.mesh import rotation

background = [15, 25, 37]


def draw(m, yaw, pitch, n):
    c, s = np.cos(np.deg2rad(pitch)), np.sin(np.deg2rad(pitch))
    R = np.array([[1, 0, 0], [0, c, -s], [0, s, c]]) @ rotation(yaw)
    z, N = Mesh(m.vertices @ R.T * 0.90, m.faces).render(0, n)
    value = (
        56
        + 165 * np.maximum(0, N @ [-0.45, 0.54, 0.71])
        + 25 * np.maximum(0, N[:, :, 2])
    )
    image = np.where(
        np.isfinite(z[:, :, None]), value[:, :, None] * [0.92, 0.97, 1], background
    )
    return Image.fromarray(image.clip(0, 255).astype("uint8")), z * 192 / (0.90 * n)


def heat(a, b):
    color = np.broadcast_to(background, (*a.shape, 3)).copy()
    ok = np.isfinite(a) & np.isfinite(b)
    v = np.clip(abs(a[ok] - b[ok]) / 12, 0, 1)[:, None]
    color[ok] = np.array([38, 86, 102]) * (1 - v) + v * [255, 95, 28]
    color[np.isfinite(a) ^ np.isfinite(b)] = [255, 59, 167]
    return Image.fromarray(color.astype("uint8"))


def panel(group, name):
    result = Image.new("RGB", (1050, 350 * len(group) + 48), "#0f1925")
    d = ImageDraw.Draw(result)
    for j, k in enumerate(["Reference", "79.3", "80.2"]):
        d.text(
            (350 * j + 13, 7),
            k,
            font=ImageFont.load_default(size=23),
            fill=["#91d5ff", "#ffbf68", "#64ecbf"][j],
        )
    for i, t in enumerate(group):
        for j, path in enumerate(paths(t)):
            im, _ = draw(Mesh.load(path), 54 - angles[t], 21, 700)
            result.paste(
                im.resize((350, 350), Image.Resampling.LANCZOS), (350 * j, 48 + 350 * i)
            )
        d.text(
            (13, 48 + 350 * i), t, font=ImageFont.load_default(size=17), fill="#91d5ff"
        )
    result.save(dst / name)


cameras = tilted + [(k, 0) for k in yaws]
if __name__ == "__main__":
    panel(["Violet", "Olive", "Copper", "Slate"], "last.png")
    panel(["Mist", "Elm", "Cedar"], "compare.png")
    panel(["Marquee", "Kiosk", "Case"], "objects.png")
    panel(["Beryl", "Coral", "Mint", "Chalk", "Vale"], "holdout.png")
    (dst / "frames").mkdir(exist_ok=True)
    data = {}
    for t in alltags:
        print(t, flush=True)
        objects = [Mesh.load(p) for p in paths(t)]
        data[t] = [os.path.relpath(p, dst) for p in paths(t)]
        for i, (yaw, pitch) in enumerate(cameras):
            frames = [draw(m, yaw, pitch, 320) for m in objects]
            im = Image.new("RGB", (960, 640), "#0f1925")
            for j, (rgb, z) in enumerate(frames):
                im.paste(rgb, (j * 320, 0))
                if j:
                    im.paste(heat(frames[0][1], z), (j * 320, 320))
                else:
                    im.paste(rgb, (0, 320))
            im.save(dst / "frames" / f"{t}-{i}.webp", quality=92, method=1)
    (dst / "paths.json").write_text(json.dumps(data))
