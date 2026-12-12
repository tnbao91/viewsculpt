import json

from detail81_hold import blind, fresh, hold, sealed
from rim82 import dst, names, previous, spec, views
from solid80_score import alltags, paths
from stereo84 import release

from viewsculpt.round_profile import proposals

datasets = {t: paths(t)[0].parent for t in alltags}
datasets.update({t: previous / t for t in [*hold, *blind, *sealed, *fresh]})
datasets.update(
    {
        "link78/" + p.name: p
        for p in (dst.parent / "link78").iterdir()
        if all((p / (k + ".png")).is_file() for k in names)
    }
)
report = {}
for t, path in datasets.items():
    if t in spec:
        continue
    vs = views(path)
    found = (
        [] if list(proposals(vs)) else [name for name, *_ in proposals(vs, shell=True)]
    )
    report[t] = found
print(len(report), {t: r for t, r in report.items() if r})
(release / "fallback.json").write_text(json.dumps(report, indent=2))
