"""Replay in a clean folder with only five PNGs and compare saved GLB bytes."""

import json
import sys
from hashlib import sha256
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

from clay_five import run
from lamp_data import names, root
from under_eval import cases

if __name__ == "__main__":
    mode = sys.argv[1]
    for tag in sys.argv[2:] or cases:
        with TemporaryDirectory() as tmp:
            src = root / mode / tag
            folder = Path(tmp)
            for name in names:
                png = name + ".png"
                copyfile(src / png, folder / png)
            path = run(folder, folder / "out", feet=True, auto_light=True)
            expected = src / ("rotated" if mode == "world" else "auto")
            data = json.loads((path.parent / "run.json").read_text())
            print(data["lighting"], flush=True)
            assert path.read_bytes() == (expected / "candidate.glb").read_bytes()
            print("MATCH", mode, tag, sha256(path.read_bytes()).hexdigest(), flush=True)
