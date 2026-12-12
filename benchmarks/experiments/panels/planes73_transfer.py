import os
import sys

import edge49_case as old
from planes73_cases import c, root

cases = ["keys", "mixed", "switches", "pad", "thin", "surface", "arch-radio", "console"]
if __name__ == "__main__":
    if sys.argv[1] == "link":
        for t in cases:
            d = root / t
            d.mkdir(exist_ok=True)
            for name, p in old.images(t.removeprefix("arch-")).items():
                path = d / (name + ".png")
                if not path.exists():
                    path.symlink_to(os.path.relpath(p, d))
            old.model(t.removeprefix("arch-")).save(d / "truth.glb")
    else:
        c.run(sys.argv[1], cases)
