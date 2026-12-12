"""Real cold-cache contention probe with two concurrent callers."""

import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image

from viewsculpt import coreml

if len(sys.argv) > 1:
    folder = Path(sys.argv[1])
    image = np.asarray(Image.open("audit/pigment/release/orb-input/front.png"))[
        :, :, :3
    ]
    n, d = coreml.infer(image, os.environ["VIEWSCULPT_MODEL"], folder)
    assert np.isfinite(d).all() and np.isfinite(n).all()
    np.save(folder / f"{sys.argv[2]}.npy", d)
else:
    with tempfile.TemporaryDirectory() as td:
        folder = Path(td)
        procs = [
            subprocess.Popen([sys.executable, __file__, td, str(i)]) for i in range(2)
        ]
        result = [p.wait() for p in procs]
        print("exit codes", result, "contents", [p.name for p in folder.iterdir()])
        assert result == [0, 0] and len(list(folder.glob("*.npz"))) == 1
        assert np.array_equal(np.load(folder / "0.npy"), np.load(folder / "1.npy"))
        assert not any(p.is_dir() for p in folder.iterdir())
