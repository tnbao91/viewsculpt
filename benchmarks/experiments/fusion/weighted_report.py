"""Re-open the exported candidates and independently measure the chosen output."""

import json

from fusion_report import summarize
from model_audit import OUT
from review_glb import review_files
from weighted_audit import dest, load_views

from audit import plot
from viewsculpt import Mesh


def main():
    truth = Mesh.load(OUT / "otter/truth.glb")
    folder = dest / "trial"
    report = json.loads((folder / "ranking.json").read_text())
    picks = {
        name: Mesh.load(folder / f"{name}.glb")
        for name, row in report["candidates"].items()
        if "error" not in row
    }
    scores = {name: summarize(obj, truth) for name, obj in picks.items()}
    (folder / "checks.json").write_text(json.dumps(scores, indent=2, allow_nan=False))
    plot(
        "weighted/trial/compare.png",
        {
            "Target": truth,
            **{k: picks[k] for k in ["legacy", "guard", report["selected"]]},
        },
        [37, 125, "front"],
        True,
    )
    for tag, files in [
        (
            "knight",
            [
                "profiles/knight-" + k
                for k in ["legacy", "weighted", "observed", "round"]
            ],
        ),
        ("bowl", ["bowl-policy", "subset/bowl-both", "lateral/bowl-direct-rows"]),
    ]:
        _, views = load_views(tag)
        rows = review_files(
            [dest / (k + ".glb") for k in files], views, dest / ("check-" + tag)
        )
        print(tag, [r["warnings"] for r in rows.values()])


if __name__ == "__main__":
    main()
