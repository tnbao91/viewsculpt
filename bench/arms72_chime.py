from arms72_data import Image, Mesh, np, root
from PIL import ImageDraw, ImageFont

p = root / "Chime"
n = 300
im = Image.new("RGB", (3 * n, n + 35), "#101b28")
draw = ImageDraw.Draw(im)
for i, (k, label) in enumerate(
    [("truth", "Reference"), ("final", "Audit .72"), ("link", "Bridge trial")]
):
    draw.text((i * n + 10, 8), label, font=ImageFont.load_default(size=18))
    m = Mesh.load(p / (k + ".glb"))
    z, g = m.render(46, 2 * n)
    lum = 55 + 175 * np.maximum(g @ [-0.52, 0.6, 0.59], 0)
    rgb = np.where(
        np.isfinite(z[..., None]), lum[..., None] * [0.94, 0.98, 1], [16, 27, 40]
    )
    im.paste(
        Image.fromarray(rgb.astype("uint8")).resize((n, n), Image.Resampling.LANCZOS),
        (i * n, 35),
    )
im.save(root / "release/chime.png")
