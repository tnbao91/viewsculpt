from pathlib import Path

import numpy as np
from trace59_blind import images as added
from trace59_blind import tests
from trace59_run import paths, tags
from trace60_unseen import cases
from trace60_unseen import images as test_images

from viewsculpt import prepare
from viewsculpt.tracks import runs

group = tags + ["blind-" + t for t in tests] + ["test-" + t for t in cases]
root = Path("audit/evidence61")


def images(t):
    return (
        test_images
        if t.startswith("test-")
        else added
        if t.startswith("blind-")
        else paths
    )(t)


def size(t):
    return 256 if t.endswith("256") or t.startswith(("blind-", "new-")) else 192


if __name__ == "__main__":
    for t in group:
        n = size(t)
        vs = prepare(images(t), n, aligned=True)
        slices = []
        for j in range(int(n * 0.75)):
            a, b = [
                runs(next(v.mask for v in vs if v.name == key)[-1 - j])
                for key in ["front", "left"]
            ]
            if not len(a) or not len(b):
                continue
            if (
                max(np.diff(a).max(), np.diff(b).max()) > n * 0.17
                or max(len(a), len(b)) > 5
                or max(len(a), len(b)) > 2 * min(len(a), len(b))
            ):
                break
            slices.append(max(len(a), len(b)))
        if slices and max(slices) > 2:
            print(t, n, len(slices), max(slices), sum(i >= 3 for i in slices))
