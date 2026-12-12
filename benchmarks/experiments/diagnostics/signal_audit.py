"""Otter-only diagnostic. Component IDs are restricted to scoring."""

import csv
from functools import lru_cache

import numpy as np
import trimesh
from fixtures import OUT, ROOT, photo
from scipy import ndimage as nd

from viewsculpt import Mesh

dest = ROOT / "audit/micro"
dest.mkdir(exist_ok=True)


@lru_cache
def target():
    obj = Mesh.load(OUT / "otter/truth.glb")
    tm = trimesh.Trimesh(obj.vertices, obj.faces, process=False)
    pieces = trimesh.graph.connected_components(
        tm.face_adjacency, nodes=np.arange(len(tm.faces)), min_len=1
    )
    small = [x for x in pieces if len(x) == 640]
    assert len(small) == 7
    others = [x for x in pieces if len(x) != 640]
    bare = Mesh(obj.vertices, obj.faces[np.concatenate(others)])
    return obj, bare


def luminance(obs):
    return np.asarray(photo(*obs))[..., 1].astype(float)


@lru_cache(maxsize=8)
def region(n, angle):
    model, bare = target()
    full = model.render(angle, n)
    clean = bare.render(angle, n)
    mask = (full[0] > clean[0] + 1e-5) & np.isfinite(clean[0])
    return mask, full, clean


def detail(obs, n, angle):
    mask, full, clean = region(n, angle)
    z, norm = obs
    valid = np.isfinite(z) & mask
    gray = luminance(obs)
    base = luminance(clean)
    truth = luminance(full)

    def blur(a):
        return a - nd.gaussian_filter(a, n / 240)

    local = (
        nd.binary_dilation(mask, iterations=max(1, n // 192))
        & np.isfinite(clean[0])
        & np.isfinite(z)
    )
    delta = blur(truth - base)[local]
    observed = blur(gray - base)[local]
    corr = np.corrcoef(delta, observed)[0, 1] if observed.std() > 1e-8 else None
    err = np.rad2deg(np.arccos(np.clip((norm[valid] * full[1][valid]).sum(1), -1, 1)))
    return dict(
        pixels=int(mask.sum()),
        covered=int(valid.sum()),
        normal=float(err.mean()),
        light=float(np.abs(gray[valid] - truth[valid]).mean()),
        line_corr=None if corr is None else float(corr),
    )


if __name__ == "__main__":
    with (dest / "signal.csv").open("w") as f:
        w = None
        for n in [192, 384, 768]:
            for angle in ["front", 37, -40]:
                m, full, bare = region(n, angle)
                dy, dx = np.where(m)
                for name, r in [
                    ("removed", bare),
                    (
                        "weighted",
                        Mesh.load(
                            ROOT / "audit/weighted/trial/weighted-support.glb"
                        ).render(angle, n),
                    ),
                ]:
                    row = dict(size=n, angle=angle, method=name, **detail(r, n, angle))
                    if w is None:
                        w = csv.DictWriter(f, fieldnames=row)
                        w.writeheader()
                    w.writerow(row)
                    print(
                        n,
                        angle,
                        name,
                        row["pixels"],
                        np.round(
                            [row["normal"], row["light"], row["line_corr"] or 0], 3
                        ),
                        flush=True,
                    )
