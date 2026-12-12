import io
import json
import sys

import trimesh
from light83 import (
    Mesh,
    extra,
    folder,
    lights,
    np,
    release,
    sealed,
    spec,
    variants,
    views,
)
from PIL import Image
from rim82 import conflicts, feature, reconstruct, samples, score, topology
from solid80_render import draw, heat

from viewsculpt.mesh import normals
from viewsculpt.unlit import export

batch = {
    "high": ["Pocket", "Dune", "Inset", "Ramp82", "Sand82", "Tilt82"],
    "side": ["Shelf82", "Vale82", "Delta", "Tray", "Well"],
    "head": ["Deep", "Lake82", "Ochre82", "Fall82"],
    "right": ["Basin82", "Copper82"],
    "below": ["Mist82"],
    "control": ["Print82", "Border82", "Plain82", "Flat82", "Raised82"],
}


def run(t, k, tag, path=None, pose=None, save=False):
    path = path or folder(t)
    ref = Mesh.load(path / "truth.glb")
    yaw, pitch = pose or (
        (spec[t], 0) if t in spec else {**variants, **extra, **sealed}[t][0][5:3:-1]
    )
    inputs = {}
    for v in views(path):
        if k == "control":
            rgb = v.rgb
        else:
            _, n = ref.render(v.name, 192)
            rgb = (0.31 + 0.69 * np.clip(n @ lights[k], 0, 1))[..., None] * [
                182,
                144,
                86,
            ]
        inputs[v.name] = np.dstack((rgb, v.mask * 255)).astype("uint8")
    r = reconstruct(
        inputs, size=192, model=None, aligned=True, color=True, check_surface=True
    )
    m = r.mesh
    # Round trip in memory to avoid retaining large intermediate meshes.
    obj = trimesh.Trimesh(
        m.vertices,
        m.faces,
        vertex_normals=normals(m.vertices, m.faces),
        vertex_colors=m.colors,
        process=False,
    )
    glb = export(obj, unlit=True)
    if save:
        (release / (t + ".glb")).write_bytes(glb)
    q = trimesh.load(io.BytesIO(glb), file_type="glb", force="mesh", process=False)
    m = Mesh(np.array(q.vertices), np.array(q.faces))
    assert not len(conflicts(m.vertices, m.faces)[0])
    vals = [
        score(a, b)
        for (_, a), (_, b) in zip(list(samples(ref))[5:], list(samples(m))[5:])
    ]
    result = {
        key: float(np.mean([v[key] for v in vals]))
        for key in ("iou", "depth_mae", "normal_deg")
    }
    result.update(
        light=k,
        truth=feature(ref, yaw, pitch),
        depth=feature(m, yaw, pitch),
        topology=list(map(int, topology(m.vertices, m.faces))),
        profile=(r.report.get("links", {}).get("profile") or {}).get("recess_depth"),
        views=[v["depth_mae"] for v in vals],
    )
    im = Image.new("RGB", (224 * 4, 224), "#0f1925")
    inp = Image.fromarray(inputs["front"]).resize((224, 224))
    im.paste(inp, (0, 0), inp)
    a, z = draw(ref, 28, 34, 224)
    b, u = draw(m, 28, 34, 224)
    for j, pic in enumerate((a, b, heat(z, u))):
        im.paste(pic, (224 * (j + 1), 0))
    im.save(release.parent / (t + tag + ".webp"), quality=90)
    print(
        t,
        k,
        tag,
        *[round(result[f], 3) for f in ("truth", "depth", "depth_mae", "iou")],
        flush=True,
    )
    return result


if __name__ == "__main__":
    tag = sys.argv[1]
    file = release / (tag + ".json")
    rows = json.loads(file.read_text()) if file.exists() else {}
    for k, tags in batch.items():
        for t in tags:
            if t not in rows:
                rows[t] = run(t, k, tag)
                file.write_text(json.dumps(rows, indent=2))
