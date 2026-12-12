"""Check the input silhouettes, including detached spans that IoU may hide."""

import numpy as np
from body_mirror import spans


def check(mesh, views, info):
    out = {}
    for v in views:
        mask = v.mask
        hit = np.isfinite(mesh.render(v.name, len(mask))[0])
        entry = dict(iou=float((mask & hit).sum() / (mask | hit).sum()))
        if v.name in ("front", "left", "right", "back"):
            roi = np.zeros_like(mask)
            for j in range(info["lo"], info["hi"] + 1):
                bands = spans(mask[j])
                if len(bands) == 2:
                    start, stop = bands[np.argmin(np.diff(bands).ravel())]
                    roi[j, start:stop] = True
            if roi.any():
                entry["recall"] = float((roi & hit).sum() / roi.sum())
        out[v.name] = entry
    return out


def accept(before, after):
    return set(after) == {"front", "left", "right", "back", "top"} and all(
        after[k]["iou"] >= before[k]["iou"] - 0.015 and after[k].get("recall", 1) >= 0.9
        for k in after
    )


if __name__ == "__main__":
    import json

    from body_mirror import detect
    from body_probe import dest, inputs
    from examples import knight_sheet
    from model_audit import DIR, OUT, tags
    from model_audit import inputs as synth

    from viewsculpt import Mesh, prepare

    src, views = inputs()
    info = detect(views)
    data = {"Prior": check(src, views, info)}
    for name in ["field-0", "tube", "broad", "soft", "fine"]:
        scores = check(Mesh.load(dest / (name + ".glb")), views, info)
        data[name] = scores
        print(
            name,
            accept(data["Prior"], scores),
            [round(x["iou"], 3) for x in scores.values()],
            [round(x["recall"], 3) for x in scores.values() if "recall" in x],
        )
    data["controls"] = {}
    for tag in [*tags[1:], "knight"]:
        v = (
            prepare(knight_sheet(), 192, aligned=True)
            if tag == "knight"
            else synth(
                Mesh.load(
                    DIR / "pot-truth.glb" if tag == "pot" else OUT / tag / "truth.glb"
                )
            )
        )
        data["controls"][tag] = detect(v)
    print(data["controls"])
    (dest / "guards.json").write_text(json.dumps(data, indent=2))
