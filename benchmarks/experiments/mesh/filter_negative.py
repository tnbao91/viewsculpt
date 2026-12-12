"""Paired synthetic relief vs changing just the frontal image."""

import json

import numpy as np
import trimesh
from curve_adjust import select
from curve_build import tube
from curve_detect import groups
from curve_fit import prepare_data
from curve_search import search
from filter_seed import more
from model_audit import ROOT, names, photo

from viewsculpt import Mesh, prepare


def run():
    data = []
    for idx in range(4):
        ball = trimesh.creation.icosphere(subdivisions=6)
        ball.vertices *= np.array([61, 55, 49])
        base = Mesh(ball.vertices / 96, ball.faces)
        items = [ball]
        t = np.linspace(0, 1, 40)
        for j in range(2):
            x = 21 + idx * 2 + 16 * t
            y = 12 - 11 * j + (2 + idx) * t + (0.5 + j) * np.sin(t * np.pi)
            z = 49 * np.sqrt(1 - (x / 61) ** 2 - (y / 55) ** 2)
            for sign in [-1, 1]:
                items.append(tube(np.column_stack([x * sign, y, z]), 0.52 + 0.06 * idx))
        combined = trimesh.util.concatenate(items)
        gt = Mesh(combined.vertices / 96, combined.faces)
        for label in ["raised", "front-only"]:
            views = prepare(
                {
                    a: photo(
                        *(gt if label == "raised" or a == "front" else base).render(
                            a, 192
                        )
                    )
                    for a in names
                },
                192,
                aligned=True,
            )
            traces = list(more(base, views, [], []))
            center, conf, _ = groups(views[0])
            inputs = prepare_data(base, views)
            fitted = [search(c, p, inputs) for c, p in traces]
            accepted = select(fitted, inputs)
            print(
                idx,
                label,
                round(center, 1),
                round(conf, 2),
                len(traces),
                len(accepted),
                [np.round(np.array(r["scores"]).sum(0), 1).tolist() for r in fitted],
                flush=True,
            )
            data.append(
                dict(
                    case=idx,
                    label=label,
                    conf=conf,
                    center=center,
                    traces=fitted,
                    accepted=len(accepted),
                    chosen=accepted,
                )
            )
    (ROOT / "audit/filter/selected-stress.json").write_text(json.dumps(data, indent=2))


if __name__ == "__main__":
    run()
