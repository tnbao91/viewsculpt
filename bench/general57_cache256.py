"""Same MoGe predictions with one model compilation, saved at audit resolution."""

import hashlib
import io
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from edge49_case import out, viewsculpt
from general57 import images
from PIL import Image

from viewsculpt import coreml


def key(rgb):
    return out / "cache" / (hashlib.sha256(rgb.tobytes()).hexdigest() + ".npz")


def install():
    def infer(rgb, model, cache):
        with np.load(key(rgb)) as data:
            return data["n"], data["d"]

    coreml.infer = infer


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        with subprocess.Popen(
            [str(out / "batch"), os.environ["VIEWSCULPT_MODEL"], "-", "-"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            env=dict(os.environ, TMPDIR=tmp + "/"),
        ) as p:
            for t in sys.argv[1:]:
                for v in viewsculpt.prepare(images(t), 256, aligned=True):
                    rgb = v.rgb.copy()
                    rgb[~v.mask] = 230
                    path = key(rgb)
                    if path.exists():
                        continue
                    x = np.asarray(
                        Image.fromarray(rgb).resize(
                            (840, 840), Image.Resampling.LANCZOS
                        )
                    )
                    f = Path(tmp) / "input"
                    (x.transpose(2, 0, 1).astype("f") / 255).tofile(f)
                    p.stdin.write((str(f) + "\n").encode())
                    p.stdin.flush()
                    data = p.stdout.read(2 * 3 * 960 * 960 * 4)
                    normal, points = (
                        np.frombuffer(data, "f")
                        .reshape(2, 3, 960, 960)
                        .transpose(0, 2, 3, 1)
                    )
                    buf = io.BytesIO()
                    np.savez(buf, normal=normal, points=points)
                    buf.seek(0)
                    n, d = coreml._read_prediction(buf, 256)
                    np.savez(path, n=n, d=d)
                    with np.load(path) as z:
                        np.testing.assert_array_equal(z["n"], n)
                        np.testing.assert_array_equal(z["d"], d)
                    print(t, v.name, flush=True)
