import json

from curve_detect import seeds
from curve_fit import fit, prepare_data
from line_probe import ROOT, src, views

dest = ROOT / "audit/lines"
if __name__ == "__main__":
    data = prepare_data(src, views)
    results = []
    for center, p in seeds(src, views):
        print("seed", center, p.round(1), flush=True)
        q, r, quality = fit(center, p, data)
        print("fit", round(r, 3), q.round(2), quality.round(1), flush=True)
        results.append(
            dict(center=center, points=q.tolist(), radius=r, scores=quality.tolist())
        )
        (dest / "trial.json").write_text(json.dumps(results, indent=2))
