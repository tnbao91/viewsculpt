import json

from body_build import verify
from fusion_report import summarize
from inverse import calibrate
from under_eval import bottom, dest, inputs, truth
from under_select import stats
from under_solid import insert

from audit import plot
from viewsculpt import Mesh


def run():
    for tag in ["hare", "cub", "rook"]:
        folder = dest / "verified" / tag
        p = json.loads((folder / "decision.json").read_text())["fit"]
        m, v = inputs(tag)
        gt = truth(tag)
        light = calibrate(m, v, True)[0][-2:]
        models = {"target": gt, "prior": m, "plain": Mesh.load(folder / "feet.glb")}
        for key, k in [("upper", 1.05), ("lip", 1.25), ("all", 1.6)]:
            try:
                out = insert(m, p, v, shrink=1.0, relax=2, lift=k)
                path = dest / (tag + "-seam-" + key + ".glb")
                out.save(path)
                out = Mesh.load(path)
                verify(out, 2)
                models[key] = out
            except ValueError as e:
                print(key, str(e)[:120], flush=True)
        for name, q in models.items():
            if name == "target":
                continue
            r = stats(q, v, light)
            b = bottom(q, gt)
            g = summarize(q, gt)
            print(
                tag,
                name,
                round(sum(r["loss"])),
                *[
                    round(float(a), 4)
                    for a in [
                        g["iou"],
                        g["depth_mae"],
                        g["normal_deg"],
                        b["base_z"],
                        b["base_angle"],
                        b["bottom_angle"],
                    ]
                ],
                flush=True,
            )
        plot(
            "underside/" + tag + "-lift.png",
            {
                k: Mesh((v.vertices - [0, -0.7, 0.12]) * 1.84, v.faces)
                for k, v in models.items()
            },
            ["bottom", "front", 60],
        )


if __name__ == "__main__":
    run()
