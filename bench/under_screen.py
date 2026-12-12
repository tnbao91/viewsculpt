import json

from fusion_report import summarize
from lod_repair import issues, validate
from under_eval import bottom, cases, dest, inputs, truth
from under_light import calibrate
from under_select import stats
from under_solid import warp

from viewsculpt import Mesh


def run():
    fits = json.loads((dest / "fits.json").read_text())
    for tag in cases:
        m, views = inputs(tag)
        gt = truth(tag)
        light = calibrate(m, views, True)[0][-2:]
        choices = {"prior": m}
        if tag != "otter":
            for key in ["snap", "recess"]:
                choices[key] = Mesh.load(dest / (tag + "-" + key + ".glb"))
        for lift in [-0.3, 0.0, 0.25]:
            try:
                q = warp(m, fits[tag]["profile"], views, lift=lift, reach=0.52)
                validate(q, validate(m))
                if issues(q)[0].size:
                    continue
                choices[f"project{lift}"] = q
            except ValueError:
                continue
        for key, q in choices.items():
            r = stats(q, views, light)
            n = summarize(q, gt)
            b = bottom(q, gt)
            print(
                tag,
                key,
                round(sum(r["loss"])),
                *[
                    round(float(x), 4)
                    for x in [
                        n["iou"],
                        n["depth_mae"],
                        n["normal_deg"],
                        b["base_z"],
                        b["base_angle"],
                    ]
                ],
                flush=True,
            )


if __name__ == "__main__":
    run()
