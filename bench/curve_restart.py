import numpy as np
from curve_detect import proposals
from curve_fit import prepare_data
from curve_search import accept, search


def resolve(src, views):
    inputs = prepare_data(src, views)
    selected = []
    history = []
    for center, p in proposals(src, views):
        row = search(center, p, inputs)
        trials = [row]
        s = np.array(row["scores"])
        if not accept(row) and s[:, 0].sum() >= 10 and s[:, 1:].sum() >= 5:
            for seed in [3, 12, 64, 123]:
                trials.append(search(center, p, inputs, seed))
        successes = [r for r in trials if accept(r)]
        if successes:
            selected.append(max(successes, key=lambda q: np.sum(q["scores"])))
        history.append(trials)
    return selected, history


if __name__ == "__main__":
    import json

    from curve_trial import dest, src, views

    selected, history = resolve(src, views)
    for trials in history:
        for r in trials:
            print(accept(r), np.round(r["scores"], 1), flush=True)
    (dest / "restart.json").write_text(json.dumps(selected, indent=2))
