import json

import numpy as np
from body_build import verify
from edge_select import loss
from filter_join import stats
from filter_trial import review
from lamp import lights, policy
from lamp_data import root, truth
from relief_probe import inputs
from relief_score import board
from transfer_review import samples
from warp_shell import field, warp

from viewsculpt import Mesh

dest = root.parent / "warp"
folder = root.parent / "filter/final"


def params(folder):
    ridges = json.loads((folder / "ridges/decision.json").read_text())
    shell = json.loads((folder / "relief/decision.json").read_text())["attempts"][0]
    return (
        np.array(shell["shell"]),
        np.array(shell["supports"]),
        ridges["parts"],
        ridges["initial"] + ridges["accepted"],
    )


if __name__ == "__main__":
    m = Mesh.load(folder / "candidate.glb")
    _, v, _ = inputs("otter", "drift", "candidate")
    with policy(True):
        light = lights(m, v)
    gt = truth("otter")
    refs = dict(samples(gt))
    base = loss(m, v, light)
    models = {"Target": gt, "Prior": m}
    print("prior", review(m, refs), stats(m), flush=True)
    for sigma, extent, front in [
        (2, 6, False),
        (1, 6, False),
        (3, 6, False),
        (2, 10, False),
        (2, 6, True),
    ]:
        delta = field(m, *params(folder), sigma, extent, front)
        for strength in [0.45, 0.85, 1.0]:
            key = f"{sigma}-{extent}-{int(front)}-{strength}"
            path = dest / (key + ".glb")
            obj = warp(m, delta, strength)
            obj.save(path)
            obj = Mesh.load(path)
            try:
                verify(obj)
            except ValueError as e:
                print(key, str(e)[:50], flush=True)
                continue
            gain = base - loss(obj, v, light)
            print(
                key,
                gain.round(),
                round(gain.sum()),
                review(obj, refs).round(5),
                stats(obj),
                flush=True,
            )
            if strength == 0.85:
                models[key] = obj
    board(models, dest / "trial.png", (-5, 31, 44), (0, 38, -55))
