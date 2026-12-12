"""Two geometries with identical five input projections but distinct hidden soles."""

import json

import numpy as np
import trimesh
from lod_repair import issues
from under_eval import dest, names, photo, truth

from audit import plot
from viewsculpt import Mesh


def recessed(source):
    v = source.vertices.astype(float) * 96
    x, y, z = v.T
    d = np.hypot(abs(x) - 18, z - 6)
    # Modify only an interior disk of each support plane. The outer rim is untouched.
    w = np.clip((8 - d) / 3, 0, 1)
    y += (y < -82.9) * w * w * (3 - 2 * w) * 6
    out = source.vertices.copy()
    out[:, 1] = y / 96
    return Mesh(out, source.faces)


def run():
    from PIL import Image
    from transfer_robot import make
    from under_eval import transfer

    src = make()
    alt = recessed(src)
    folder = dest / "ambiguity"
    folder.mkdir(exist_ok=True)
    alt.save(folder / "recessed.glb")
    loaded = Mesh.load(folder / "recessed.glb")
    for mesh in (truth("robot"), loaded):
        t = trimesh.Trimesh(mesh.vertices, mesh.faces, process=False)
        if (
            not t.is_volume
            or t.body_count != 1
            or t.euler_number != 0
            or issues(mesh)[0].size
        ):
            raise ValueError("Invalid control")
        print("Reference faces below 1e-12", int((t.area_faces < 1e-12).sum()))
    record = {}
    for angle in names + ["bottom"]:
        a, b = [m.render(angle, 192) for m in [src, alt]]
        x, y = [np.asarray(photo(*q)) for q in [a, b]]
        if angle in names:
            original = np.asarray(Image.open(transfer / "robot" / (angle + ".png")))
            if not np.array_equal(x, original):
                raise ValueError("Input mismatch")
            other = [
                np.asarray(photo(*obj.render(angle, 192)))
                for obj in (truth("robot"), loaded)
            ]
            if not np.array_equal(*other):
                raise ValueError("GLB roundtrip mismatch")
        common = np.isfinite(a[0]) & np.isfinite(b[0])
        dz = abs(a[0][common] - b[0][common])
        record[angle] = dict(
            changed_pixels=int(np.any(x != y, axis=2).sum()),
            max_depth_change=float(dz.max()),
            depth_change_over_1=int((dz > 1).sum()),
        )
        print(angle, record[angle])
    if any(
        record[k]["changed_pixels"] or record[k]["max_depth_change"] > 1e-6
        for k in names
    ):
        raise ValueError("Change visible from inputs")
    if record["bottom"]["max_depth_change"] < 5:
        raise ValueError("No material change")
    proposal = Mesh.load(dest / "verified/robot/feet.glb")
    z = proposal.render("bottom", 192)[0]
    a, b = [m.render("bottom", 192)[0] for m in [src, alt]]
    ok = np.isfinite(a) & np.isfinite(b) & np.isfinite(z)
    a, b, z = a[ok], b[ok], z[ok]
    changed = abs(a - b) > 1
    record["affected"] = {
        k: float(abs(t[changed] - z[changed]).mean())
        for k, t in [("flat", a), ("recessed", b)]
    }
    print(record["affected"])
    (folder / "comparison.json").write_text(json.dumps(record, indent=2))
    plot(
        "underside/ambiguity/compare.png",
        {"Flat": src, "Recessed": alt, "Output": proposal},
        ["front", "left", "top", "bottom"],
    )


if __name__ == "__main__":
    run()
