from body_eval import report
from body_probe import dest, inputs
from curve_polish import log
from part_metrics import regions
from signal_audit import target

from audit import plot
from viewsculpt import Mesh

if __name__ == "__main__":
    src, _ = inputs()
    models = {"Prior": src, "Candidate": Mesh.load(dest / "verified/body.glb")}
    gt = target()[0]
    report(models, "compare")
    plot("body/full.png", {"Target": gt, **models}, ["front", 55, 125, -55])
    plot("body/errors.png", {"Target": gt, **models}, ["top", 75, 155, -115], True)
    eye = regions(gt)["eyes"]
    with (dest / "face.csv").open("w") as f:
        writer = None
        for name, m in models.items():
            writer = log(name, m, gt, eye, writer, f)
