import sys
import time
from pathlib import Path

import general57_score as score
from general57 import edge49_batch, images, reconstruct, tags
from general57 import root as root
from general57_fresh import fresh
from general57_pose import poses

out = Path("audit/limb58")
alltags = tags + fresh + [t + "-256" for t in poses]
if __name__ == "__main__":
    edge49_batch.install()
    score.root = out
    for t in (
        sys.argv[1:] if not sys.argv[1].isdigit() else alltags[int(sys.argv[1]) :: 4]
    ):
        d = out / t
        d.mkdir(exist_ok=True)
        for k in ["truth.glb", "final.glb", "final-score.csv", "final-views.csv"]:
            dest = d / k.replace("final", "standard")
            if not dest.exists():
                dest.symlink_to(Path("../../general57") / t / k)
        start = time.monotonic()
        r = reconstruct(images(t), size=256 if t.endswith("256") else 192, aligned=True)
        r.save(d / "final.glb")
        print(
            t,
            time.monotonic() - start,
            r.report["multiview"].get("branches"),
            r.report["multiview"]["mask_errors"],
            flush=True,
        )
        score.audit(t, "final")
