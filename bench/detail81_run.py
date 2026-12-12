import sys
from pathlib import Path

from solid80_cases import inputs, reconstruct

dst = Path("audit/detail81")
if __name__ == "__main__":
    for t in sys.argv[2:]:
        r = reconstruct(
            inputs(t),
            size=192,
            aligned=True,
            model=None,
            check_surface=True,
            color=True,
        )
        r.save(dst / (t + sys.argv[1] + ".glb"))
        print(t, r.report.get("links", {}).get("profile"), flush=True)
