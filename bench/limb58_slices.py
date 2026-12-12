import numpy as np
from general57 import Mesh, root
from PIL import Image, ImageDraw


def section(m, n, row):
    v = m.vertices * n / 2 + (n - 1) / 2
    y = n - 1 - row + 0.0001
    tri = v[m.faces]
    tri = tri[(tri[:, :, 1].min(1) < y) & (tri[:, :, 1].max(1) >= y)]
    b = np.roll(tri, 1, axis=1)
    k = (tri[:, :, 1] < y) != (b[:, :, 1] < y)
    a, b = tri[k], b[k]
    p = (a + (b - a) * ((y - a[:, 1]) / (b[:, 1] - a[:, 1]))[:, None]).reshape(-1, 2, 3)
    a, b = p[:, 0], p[:, 1]
    i, z = np.where((a[:, 2, None] < np.arange(n)) != (b[:, 2, None] < np.arange(n)))
    x = a[i, 0] + (b[i, 0] - a[i, 0]) * (z - a[i, 2]) / (b[i, 2] - a[i, 2])
    out = np.zeros((n, n), int)
    np.add.at(out, (z, np.ceil(x).astype(int)), 1)
    return out.cumsum(1) % 2 > 0


if __name__ == "__main__":
    im = Image.new("RGB", (1024, 768))
    for i, t in enumerate(["chair-256", "horse-up-256", "horse-up"]):
        n = 256
        a, b = [Mesh.load(root / t / (k + ".glb")) for k in ["truth", "final"]]
        for j, r in enumerate([148, 163, 179, 196]):
            A, B = [section(m, n, r) for m in (a, b)]
            rgb = np.uint8(
                [[16, 27, 40], [255, 53, 103], [65, 215, 246], [240, 240, 240]]
            )[A + 2 * B]
            im.paste(Image.fromarray(rgb), (256 * j, i * 256))
            ImageDraw.Draw(im).text(
                (256 * j + 4, i * 256 + 4),
                f"{t} {r} +{(B & ~A).sum()} -{(A & ~B).sum()}",
            )
    im.save("audit/limb58/sections.png")
