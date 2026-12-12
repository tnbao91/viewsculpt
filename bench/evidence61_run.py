import sys
import time
from pathlib import Path

import general57_score as score
from evidence61_cases import group, images, root, size
from general57 import edge49_batch

import viewsculpt

if __name__ == "__main__":
    print(viewsculpt.__file__, flush=True)
    score.root = root
    edge49_batch.install()
    order = group[-4:] + group[:-4]
    for t in order[int(sys.argv[1]) :: 3]:
        p = root / t
        p.mkdir(exist_ok=True)
        for k in [
            "truth.glb",
            "final.glb",
            "final-score.csv",
            "final-views.csv",
            "final.json",
        ]:
            dest = p / k.replace("final", "standard")
            if not dest.exists():
                dest.symlink_to(Path("../../trace60") / t / k)
        start = time.monotonic()
        r = viewsculpt.reconstruct(images(t), size=size(t), aligned=True)
        print(
            t,
            time.monotonic() - start,
            r.report["multiview"].get("contacts"),
            flush=True,
        )
        r.save(p / "final.glb")
        score.audit(t, "final")
