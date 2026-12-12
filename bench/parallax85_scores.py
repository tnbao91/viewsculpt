import json

import numpy as np
from parallax85 import old, release


def data(key, path=release):
    return json.loads((path / (key + ".json")).read_text())


def stats(values):
    return dict(
        count=len(values),
        **{
            key: float(np.mean([r[key] for r in values]))
            for key in ["depth_mae", "iou", "normal_deg"]
        },
        hits=sum(abs(r["depth"] - r["truth"]) <= 2 for r in values)
        if "depth" in values[0]
        else None,
    )


def groups():
    prev = {}
    for f in ["top_blind", "top_unseen", "top_independent", "top_validation"]:
        prev.update(data(f, old.release))
    return {
        "blind": (data("base_blind"), data("final_blind")),
        "development": (prev, data("final")),
        "prior": (data("top", old.release), data("prior")),
        "external": (data("base_external"), data("final_external")),
        "cpu": (data("final_external"), data("smooth_external")),
        "turn": (data("raw_external"), data("smooth_turn_external")),
        "archive": (data("old_external"), data("smooth_archive_external")),
        "fresh": (data("baseline_external"), data("smooth_new_external")),
        "holdout": (data("control_external"), data("holdout_external")),
        "model": (data("final_external"), data("moge_external")),
    }


if __name__ == "__main__":
    out = {}
    for group, (a, b) in groups().items():
        print(group, len(a), len(b))
        row = {}
        for tag, vals in [("before", a), ("after", b)]:
            row[tag] = stats([vals[t] for t in b])
            print(
                tag, *[round(v, 4) if v is not None else "-" for v in row[tag].values()]
            )
        change = {
            t: round(b[t]["depth_mae"] - a[t]["depth_mae"], 5)
            for t in b
            if abs(b[t]["depth_mae"] - a[t]["depth_mae"]) > 1e-5
        }
        print(change)
        out[group] = dict(**row, changes=change)
    (release / "summary.json").write_text(json.dumps(out, indent=2))
    for k in ("world", "camera"):
        print(
            k,
            sum(v is not None and v < 0 for v in data("final_holdout")["Raised82"][k]),
        )
