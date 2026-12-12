"""Replay with five PNGs per build and compare with the standalone refinement."""

import json
import shutil
import sys
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from clay_five import run
from relief_run import dest, folder, names

if __name__ == "__main__":
    for spec in sys.argv[1:]:
        source, baseline = folder(*spec.split("/"))
        with TemporaryDirectory() as temp:
            work = Path(temp)
            for k in names:
                shutil.copyfile(source / (k + ".png"), work / (k + ".png"))
            result = run(work, work / "build", feet=True, auto_light=True, relief=True)
            saved = dest / "final" / spec
            decision = json.loads((saved / "decision.json").read_text())
            assert decision == json.loads(
                (result.parent / "relief/decision.json").read_text()
            ), spec
            expected = (
                saved / "relief.glb"
                if decision["status"] == "accepted"
                else baseline / "candidate.glb"
            )
            if result.read_bytes() != expected.read_bytes():
                raise ValueError("Mismatch " + spec)
            print("MATCH", spec, sha256(result.read_bytes()).hexdigest(), flush=True)
