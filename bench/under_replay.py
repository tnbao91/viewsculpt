"""Compare a clean full pipeline run with the standalone post-process."""

import sys
from hashlib import sha256
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

from clay_five import run
from model_audit import OUT, names
from under_eval import cases, dest, transfer


def main(tags):
    for tag in tags:
        source = (
            OUT if tag == "otter" else transfer if tag in cases else dest / "holdout"
        ) / tag
        with TemporaryDirectory() as d:
            folder = Path(d)
            for k in names:
                copyfile(source / (k + ".png"), folder / (k + ".png"))
            result = run(folder, folder / "build", feet=True)
            expected = dest / "verified" / tag / "feet.glb"
            if not expected.exists():
                if tag not in ("stagger", "raised"):
                    raise ValueError(tag)
                expected = source / "baseline/candidate.glb"
            if result.read_bytes() != expected.read_bytes():
                raise ValueError("Mismatch: " + tag)
            print("MATCH", tag, sha256(result.read_bytes()).hexdigest(), flush=True)


if __name__ == "__main__":
    main(sys.argv[1:] or [*cases, "paired", "stagger", "raised"])
