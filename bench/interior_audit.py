"""Separate depth discontinuities from local detail. Never used to select a candidate."""

import csv

import numpy as np
from fixtures import photo
from fusion_report import read
from model_audit import DIR, OUT, N, tags
from scipy import ndimage as nd

from viewsculpt import Mesh


def high(z, mask):
    return z - nd.gaussian_filter(np.where(mask, z, 0.0), 2) / np.maximum(
        1e-8, nd.gaussian_filter(mask.astype(float), 2)
    )


def compare(a, b):
    t, p = a
    z, n = b
    target, seen = np.isfinite(t), np.isfinite(z)
    valid = nd.binary_erosion(target & seen, iterations=4)
    jump = (
        nd.maximum_filter(t, 3) - nd.minimum_filter(np.where(target, t, np.inf), 3) > 6
    )
    safe = valid & ~nd.binary_dilation(jump, iterations=4)
    detail = high(t, target)[safe]
    est = high(z, seen)[safe]
    light = np.abs(
        np.asarray(photo(t, p))[..., :3].astype(float)
        - np.asarray(photo(z, n))[..., :3]
    )
    return dict(
        samples=int(safe.sum()),
        coverage=safe.sum() / target.sum(),
        interior_corr=np.corrcoef(detail, est)[0, 1],
        interior_mae=np.mean(abs(detail - est)),
        shading_mae=light[target & seen].mean(),
        missing=(target & ~seen).sum() / target.sum(),
    )


def main():
    with (DIR / "interior.csv").open("w") as f:
        writer = None
        for tag in tags:
            truth = Mesh.load(
                DIR / "pot-truth.glb" if tag == "pot" else OUT / tag / "truth.glb"
            )
            pick = read(DIR / f"{tag}-selection.csv")[0]["method"]
            ref = truth.render("front", N)
            for label, method, path in [
                ("current", "legacy", DIR / f"{tag}-legacy.glb"),
                ("selected", pick, DIR / f"{tag}-{pick}.glb"),
                ("normal", pick, DIR / "normals" / f"{tag}.glb"),
            ]:
                row = dict(
                    asset=tag,
                    label=label,
                    method=method,
                    **compare(ref, Mesh.load(path).render("front", N)),
                )
                if writer is None:
                    writer = csv.DictWriter(f, fieldnames=row)
                    writer.writeheader()
                writer.writerow(row)
                print(tag, label, np.round(list(row.values())[4:], 4))


if __name__ == "__main__":
    main()
