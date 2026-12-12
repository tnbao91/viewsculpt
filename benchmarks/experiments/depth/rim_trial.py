import sys

import numpy as np
from lamp import lights, policy
from PIL import Image, ImageDraw
from plane_review import Mesh, dest, names, photo, read, target, verify
from rim import resample, smooth, weights
from warp_build import fix, loss, masks, supported

from viewsculpt import prepare

root = dest.parent / "rim"


def case(tag):
    folder = dest.parent / "nested/release" / tag
    if tag == "pad":
        folder = dest / tag
        path = folder / "auto/candidate.glb"
        rec = read(folder / "auto/nested/decision.json")
    elif tag in ["radio", "console"]:
        folder = dest / tag
        build = folder / ("replay" if tag == "radio" else "cpu")
        path = build / "candidate.glb"
        rec = read(build / "planes/decision.json")["pocket"]
    else:
        path = folder / "after.glb"
        rec = read(folder / "decision.json")
    v = prepare({k: folder / (k + ".png") for k in names}, 192, aligned=True)
    p = rec["params"].copy()
    if "trials" in rec:
        q = next(r for r in rec["trials"] if r["file"] == rec["selected"])
        for k in ["width", "height"]:
            p[k] -= q["shrink"]
    return path, v, next(a for a in v if a.name == rec["view"]), p


def region(p, n):
    y, x = np.indices((n, n))
    x, y = [(i + 0.5) * 192 / n - 0.5 for i in (x, y)]
    a, b = abs(x - p["u"]) - p["width"], abs(y - p["v"]) - p["height"]
    return abs(np.maximum(a, b)) < 3


def metrics(m, view, p, ref):
    n = len(ref[0])
    z, g = m.render(view.name, n)
    mask = region(p, n) & np.isfinite(z) & np.isfinite(ref[0])
    ang = np.rad2deg(np.arccos(np.clip((g[mask] * ref[1][mask]).sum(1), -1, 1)))
    return np.array(
        [
            np.mean(abs(z[mask] - ref[0][mask])) * 192 / n,
            np.mean(ang),
            np.percentile(ang, 95),
        ]
    )


def run(tag):
    path, vs, v, p = case(tag)
    m = Mesh.load(path)
    gt = target(tag)
    light = lights(m, vs)
    base = loss(m, vs, light)
    before = masks(m, vs)
    e = verify(m, None)["euler"]
    ref = gt.render(v.name, 768)
    print(tag, "weights", np.sum(weights(m, v, p) > 0), "ref", p, flush=True)
    models = {"GT": gt, "Prior": m}
    for size in [0, 1, 0.75]:
        obj = resample(m, v, p, size) if size else m
        for steps in [0, 2, 5, 10, 20]:
            if not size and not steps:
                continue
            key = f"{size}-{steps}"
            try:
                r = fix(smooth(obj, v, p, steps))[0]
                file = root / (tag + "-" + key + ".glb")
                r.save(file)
                r = Mesh.load(file)
                verify(r, e)
                models[key] = r
            except ValueError as ex:
                print(key, str(ex)[:60])
    for k, r in models.items():
        gain = base - loss(r, vs, light)
        print(
            tag,
            k,
            len(r.faces),
            metrics(r, v, p, ref).round(3),
            gain.round(1),
            supported(gain, before, masks(r, vs)),
            flush=True,
        )
    board(tag, models, v, p)


def board(tag, models, v, p):
    out = Image.new("RGB", (4 * 344, ((len(models) + 3) // 4) * 210), "#202730")
    d = ImageDraw.Draw(out)
    for i, (k, m) in enumerate(models.items()):
        render = photo(*m.render(v.name, 1152))
        x = int(6 * (p["u"] + 0.5))
        y = int(6 * (p["v"] + 0.5 + p["height"]))
        crop = render.crop((x - 215, y - 148, x + 125, y + 34))
        pos = (i % 4 * 344, i // 4 * 210)
        out.paste(crop, (pos[0], pos[1] + 20), crop)
        d.text(pos, k, fill="white")
    out.save(root / (tag + ".png"))


if __name__ == "__main__":
    for t in sys.argv[1:]:
        with policy(t == "robot"):
            run(t)
