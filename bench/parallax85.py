import json
import sys
from pathlib import Path

import light83_run as r
import stereo84_blind as old

release = Path("audit/parallax85/release")
objects = old.objects | old.unseen | old.independent | old.validation
if __name__ == "__main__":
    r.release = release
    tag = sys.argv[1]
    out = {}
    for t in sys.argv[2:] or objects:
        p = objects[t][0]
        out[t] = r.run(
            t,
            "control",
            tag,
            path=old.release.parent / t,
            pose=(p[5], p[4]),
            save=False,
        )
        (release / (tag + ".json")).write_text(json.dumps(out, indent=2))
