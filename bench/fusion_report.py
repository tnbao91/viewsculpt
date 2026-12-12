"""Re-score exported GLBs in isolation. Verify that stored values are reproducible."""

import csv
import json

import numpy as np
from model_audit import DIR, OUT, N, tags
from oblique_audit import renders

from audit import plot
from viewsculpt import Mesh
from viewsculpt.metrics import score


def read(file):
    with file.open() as f:
        return list(csv.DictReader(f))


def summarize(obj, refs):
    def allviews(m):
        yield from renders(m)
        for a in [37, 65, 125, 155, -135, -45]:
            yield m.render(a, N)

    data = [score(a, b) for a, b in zip(allviews(refs), allviews(obj), strict=True)]
    front = score(refs.render("front", N), obj.render("front", N))
    stats = {
        k: float(np.mean([r[k] for r in data]))
        for k in ["iou", "depth_mae", "normal_deg", "detail_corr"]
    }
    return dict(
        **stats,
        worst_iou=min(r["iou"] for r in data),
        front_detail=front["detail_corr"],
        front_angle=front["normal_deg"],
    )


def main():
    assert len(read(DIR / "model.csv")) == 30
    rows = []
    for tag in tags:
        truth = Mesh.load(
            DIR / "pot-truth.glb" if tag == "pot" else OUT / tag / "truth.glb"
        )
        pick = read(DIR / f"{tag}-selection.csv")[0]["method"]
        models = {"Target": truth}
        for label, method in [("Current", "legacy"), ("Selected", pick)]:
            obj = Mesh.load(DIR / f"{tag}-{method}.glb")
            models[label] = obj
            stats = summarize(obj, truth)
            seen = [
                r
                for r in read(DIR / f"{tag}.csv")
                if r["method"] == method and r["angle"].lstrip("-").isdigit()
            ]
            oblique = [
                r for r in read(DIR / "oblique" / f"{tag}.csv") if r["method"] == method
            ]
            assert len(seen) == len(oblique) == 6
            assert all(r["watertight"] == "True" and r["parts"] == "1" for r in oblique)
            for k in ["iou", "depth_mae", "normal_deg", "detail_corr"]:
                assert np.isclose(
                    stats[k], np.mean([float(r[k]) for r in seen + oblique]), atol=1e-6
                )
            rows.append(dict(asset=tag, label=label, method=method, **stats))
            print(tag, label, method, np.round(list(stats.values()), 4), flush=True)
        if pick != "legacy":
            plot(f"fusion/{tag}-review.png", models, [37, 125, -45, "front"], True)
    with (DIR / "summary.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    for label in ["Current", "Selected"]:
        print(
            label,
            np.round(
                [np.mean([r[k] for r in rows if r["label"] == label]) for k in stats], 4
            ),
        )
    folder = DIR / "from-images"
    if (folder / "ranking.json").exists():
        truth = Mesh.load(OUT / "otter/truth.glb")
        pick = json.loads((folder / "ranking.json").read_text())["selected"]
        data = {
            key: summarize(Mesh.load(folder / f"{key}.glb"), truth)
            for key in ["legacy", pick]
        }
        (folder / "check.json").write_text(json.dumps(data, indent=2))
        print(data)


if __name__ == "__main__":
    main()
