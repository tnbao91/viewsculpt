"""Optional Apple Silicon MoGe-2 adapter, with content-addressed local caching."""

import hashlib
import os
import signal
import subprocess
import sys
import tempfile
import warnings
from contextlib import contextmanager
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage as nd

from ..inputs.images import unit


@contextmanager
def _prediction_slot(cache):
    # Avoid competing Metal model compilations on cache misses. Cache hits
    # never acquire this lock. Closing the descriptor releases it after errors.
    if sys.platform != "darwin":
        yield
        return
    import fcntl

    with (cache / ".moge.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def _run_prediction(exe, model, work):
    """Retry only the observed transient Metal shape assertion, once."""
    args = [str(exe), str(model), str(work / "input"), str(work)]
    for attempt in range(2):
        result = subprocess.run(
            args,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            # The parent owns cleanup even when a Metal abort skips Swift defer.
            env=dict(os.environ, TMPDIR=str(work.resolve()) + os.sep),
        )
        message = result.stderr
        known = (
            result.returncode == -signal.SIGABRT
            and b"MPSGraphTensorData" in message
            and b"shape.count = 0 != strides.count = 4" in message
        )
        if attempt == 0 and known:
            warnings.warn(
                "MoGe hit a Metal tensor shape assertion. Retrying once.",
                RuntimeWarning,
                stacklevel=2,
            )
            continue
        if message:
            sys.stderr.write(message.decode("utf-8", errors="replace"))
        result.check_returncode()
        return


def infer(rgb, model, cache=None):
    model = Path(model).expanduser().resolve()
    if not model.is_dir():
        raise FileNotFoundError(model)
    src = Path(__file__).with_name("MoGe.swift")
    cache = Path(cache or Path.home() / ".cache" / "viewsculpt")
    cache.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(src.read_bytes())
    exe = cache / ("moge-" + digest.hexdigest()[:14])
    digest.update(str(model).encode())
    for f in sorted(model.rglob("*")):
        if f.is_file():
            digest.update(
                str(
                    (f.relative_to(model), f.stat().st_size, f.stat().st_mtime_ns)
                ).encode()
            )
    pixels = np.asarray(
        Image.fromarray(rgb).resize((840, 840), Image.Resampling.LANCZOS)
    )
    digest.update(pixels.tobytes())
    path = cache / (digest.hexdigest() + ".npz")
    if not path.exists():
        with _prediction_slot(cache), tempfile.TemporaryDirectory(dir=cache) as td:
            if path.exists():
                return _read_prediction(path, len(rgb))
            work = Path(td)
            if not exe.exists():
                subprocess.run(
                    ["swiftc", "-O", str(src), "-o", str(work / "runner")], check=True
                )
                os.replace(work / "runner", exe)
            (pixels.transpose(2, 0, 1).astype("f") / 255).tofile(work / "input")
            _run_prediction(exe, model, work)

            def read(key):
                return (
                    np.fromfile(work / key, "f").reshape(3, 960, 960).transpose(1, 2, 0)
                )

            np.savez(work / "out.npz", normal=read("normal"), points=read("points"))
            os.replace(work / "out.npz", path)
    return _read_prediction(path, len(rgb))


def _read_prediction(path, n):
    with np.load(path) as raw:
        normal = nd.zoom(raw["normal"], (n / 960, n / 960, 1), order=1) * [1, -1, -1]
        pts = nd.zoom(raw["points"], (n / 960, n / 960, 1), order=1)
    # Estimate local XY scale from projection rays rather than assuming focal length.
    z = pts[:, :, 2]
    slope = np.diff(pts[:, :, 0] / np.maximum(z, 1e-5), axis=1)
    scale = max(1e-6, float(np.median(slope)) * float(np.median(z)))
    return unit(normal), -z / scale


def predict(view, model, tiles=1, cache=None):
    rgb = view.rgb.copy()
    rgb[~view.mask] = 230
    view.normal, view.depth = infer(rgb, model, cache)
    if tiles <= 1:
        return
    n = len(rgb)
    side = min(n, int(np.ceil(1.28 * n / tiles)))
    x = np.linspace(-1, 1, side)
    window = np.maximum(0, 1 - x * x)
    window = np.outer(window, window) ** 2
    total = view.normal * 0.3
    for y in np.linspace(0, n - side, tiles).astype(int):
        for x0 in np.linspace(0, n - side, tiles).astype(int):
            sl = np.s_[y : y + side, x0 : x0 + side]
            if view.mask[sl].mean() < 0.06:
                continue
            local, _ = infer(rgb[sl], model, cache)
            confident = np.clip(
                (np.sum(local * view.normal[sl], axis=2) - 0.25) * 2, 0, 1
            )
            total[sl] += local * (window * confident)[:, :, None]
    view.normal = unit(total)
