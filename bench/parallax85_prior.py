import json
import sys
from pathlib import Path

import light83_run as r
from light83_blind import objects

dst = Path("audit/parallax85")
release = dst / "release"
src = r.release
if __name__ == "__main__":
    r.release = release
    tag = sys.argv[1]
    samples = {t: (src.parent / t, p[0][5:3:-1], "control") for t, p in objects.items()}
    samples.update({t: (None, None, k) for k, ts in r.batch.items() for t in ts})
    order = sys.argv[2:] or [
        "Raised82",
        "Vault",
        "Quartz",
        "Cut",
        *[t for t in samples if t not in ("Raised82", "Vault", "Quartz", "Cut")],
    ]
    file = release / (tag + ".json")
    results = json.loads(file.read_text()) if file.exists() else {}
    for t in order:
        if t in results:
            continue
        path, pose, light = samples[t]
        results[t] = r.run(t, light, tag, path=path, pose=pose)
        file.write_text(json.dumps(results, indent=2))
