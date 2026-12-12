"""Rebuild fragmented cases from RGB, with measurements kept separate from .59."""

import sys
from pathlib import Path

from trace59_blind import edge49_batch, images, reconstruct, score
from trace59_run import paths, tags

import viewsculpt

out = Path("audit/trace60")
if __name__ == "__main__":
    print(viewsculpt.__file__, flush=True)
    edge49_batch.install()
    score.root = out
    group = tags + ["blind-tripod", "blind-saddle"]
    for tag in group[int(sys.argv[1]) :: 3] if sys.argv[1].isdigit() else sys.argv[1:]:
        p = out / tag
        p.mkdir(exist_ok=True)
        for k in [
            "truth.glb",
            "final.glb",
            "final-views.csv",
            "final-score.csv",
            "final.json",
        ]:
            dest = p / k.replace("final", "standard")
            if not dest.exists():
                dest.symlink_to(Path("../../trace59") / tag / k)
        seq = images(tag) if tag.startswith("blind-") else paths(tag)
        r = reconstruct(
            seq,
            size=256
            if tag.startswith(("new-", "blind-")) or tag.endswith("256")
            else 192,
            aligned=True,
        )
        print(tag, r.report["multiview"].get("trace"), flush=True)
        r.save(p / "final.glb")
        score.audit(tag, "final")
