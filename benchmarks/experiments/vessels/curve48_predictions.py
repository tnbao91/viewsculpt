"""Cache the exact small tensors returned by infer for the 192 px benchmark."""

import hashlib
import tempfile

import numpy as np
import research_maps as coreml
from curve48_case import out


def install():
    predict = coreml.infer

    def infer(rgb, model, cache):
        if cache != out / "cache":
            return predict(rgb, model, cache)
        path = cache / (hashlib.sha256(rgb.tobytes()).hexdigest() + ".small.npz")
        if not path.exists():
            with tempfile.TemporaryDirectory(dir=cache) as work:
                n, d = predict(rgb, model, work)
            np.savez(path, normal=n, depth=d)
            with np.load(path) as check:
                np.testing.assert_array_equal(n, check["normal"])
                np.testing.assert_array_equal(d, check["depth"])
        with np.load(path) as data:
            return data["normal"], data["depth"]

    coreml.infer = infer
