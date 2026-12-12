"""Off-axis attachments and a curved control held out from the frozen wheel."""

import sys

from arms72_data import Image, Mesh, bar, box, c, np, root, tm

blind = ["Radio", "Chime", "Dials", "Arc"]


def sphere(x, r):
    obj = tm.creation.icosphere(subdivisions=3, radius=r)
    obj.apply_translation(x)
    return obj


def build():
    examples = [
        [
            box((118, 81, 64), (0, -30, 0)),
            bar((-26, -36, 26), (-26, -36, 38), 26),
            bar((34, -16, 30), (34, -16, 39), 11),
            bar((46, 2, 0), (46, 80, -67), 1.7),
        ],
        [
            sphere((0, -23, 0), 55),
            bar((47, -10, 0), (61, -10, 0), 6),
            bar((59, -10, 0), (59, 74, 66), 2.1),
        ],
        [
            bar((0, -25, -23), (0, -25, 23), 48),
            bar((0, -25, -10), (76, 62, -55), 1.4),
            bar((0, -25, 10), (-76, 62, 55), 1.4),
        ],
        [box((78, 58, 66), (0, -48, 0))]
        + [bar(a, b, 2.8) for a, b in zip(curve[:-1], curve[1:])]
        + [sphere(p, 2.8) for p in curve[1:-1]],
    ]
    for tag, parts in zip(blind, examples):
        p = root / tag
        p.mkdir(exist_ok=True)
        m = tm.boolean.union(parts, engine="manifold")
        assert m.is_volume and m.body_count == 1
        obj = Mesh(m.vertices / 96, m.faces)
        obj.save(p / "truth.glb")
        for name in c.names:
            z, n = obj.render(name, 192)
            gain = 0.34 + 0.64 * np.clip(n @ [0.33, 0.42, 0.84], 0, 1)
            rgb = gain[:, :, None] * [88, 175, 198]
            Image.fromarray(
                np.dstack([rgb, 255 * np.isfinite(z)]).astype("uint8")
            ).save(p / (name + ".png"))
    print("ready", flush=True)
    c.cache(blind)


if __name__ == "__main__":
    if sys.argv[1] == "build":
        curve = [
            (43 * np.sin(t), -25 + t * 39, t * 10) for t in np.linspace(0, 2.5, 12)
        ]
        build()
    else:
        c.run(sys.argv[1], blind)
