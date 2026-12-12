"""Score each candidate against the best single and paired profiles per camera."""

import numpy as np
from light64_cases import cases, images

from viewsculpt import prepare
from viewsculpt.lighting_profile import library
from viewsculpt.tracks import runs


def metrics(vs):
    results = []
    for v in vs:
        if v.name == "top":
            continue
        spans = runs(v.mask[96])
        if len(spans) != 2:
            raise ValueError("count")
        for lo, hi in spans:
            y = np.median(v.rgb[70:130, lo:hi].astype(float).mean(2), axis=0)
            y -= y.mean()
            signs, d, lib = library(hi - lo)
            corr = lib @ (y / np.linalg.norm(y))
            ids = [np.argmax(corr - 4 * (signs != s)) for s in [-1, 1, 0]]
            results.append([*corr[ids], *d[ids[:2]]])
    return np.array(results)


if __name__ == "__main__":
    for t in list(cases)[:10]:
        vs = prepare(images(t), 192, aligned=True)
        try:
            r = metrics(vs)
            print(t, np.round(r[:2], 3), flush=True)
        except ValueError as exc:
            print(t, exc)
