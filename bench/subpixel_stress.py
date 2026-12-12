"""Compare integer registration and recovery on raster shifts and camera shifts."""

import csv
from collections import Counter

import numpy as np
from arch_fixture import names, photo
from freeform import Mesh, reference
from PIL import Image
from register_cases import root, tags
from scipy.ndimage import shift
from subpixel_build import dest
from subpixel_probe import warp

from viewsculpt import prepare, prepare_registered, register_views
from viewsculpt.images import ROT


def independent(a, dy, dx):
    bg = a.astype(float)
    bg[..., :3] *= bg[..., 3:] / 255
    b = shift(bg, (dy, dx, 0), order=1, mode="constant")
    b[..., :3] *= 255 / np.maximum(b[..., 3:], 1e-9)
    return np.clip(b.round(), 0, 255).astype("uint8")


def render(m, k, dy=0, dx=0):
    delta = ROT[k].T @ np.array([dx, -dy, 0]) / 96
    z, n = Mesh(m.vertices + delta, m.faces).render(k, 768)
    return np.asarray(photo(z, n).resize((192, 192), Image.Resampling.BOX))


def variants():
    rng = np.random.default_rng(7619)
    for tag in tags:
        data = dict(np.load(root / f"{tag}.npz"))
        for k, a in data.items():
            for f in [0.25, 0.5, 0.75]:
                dy, dx = -1 - f, 2 + f
                yield tag, k, str(f), data, warp(a, dy, dx), dy, dx
            dy, dx = rng.uniform(-6, 6, 2)
            yield tag, k, "scipy", data, independent(a, dy, dx), dy, dx
            yield (
                tag,
                k,
                "bicubic",
                data,
                warp(a, dy, dx, Image.Resampling.BICUBIC),
                dy,
                dx,
            )
    for tag in ["fandisk", "rocker-arm", "cow"]:
        m = reference(tag)
        clean = {k: render(m, k) for k in names}
        binary = {k: np.asarray(photo(*m.render(k, 192))) for k in names}
        for k in names:
            dy, dx = rng.uniform(-6, 6, 2)
            yield tag, k, "new-scipy", binary, independent(binary[k], dy, dx), dy, dx
            yield tag, k, "render", clean, render(m, k, dy, dx), dy, dx
            yield tag, k, "soft-clean", clean, clean[k], 0, 0
            yield tag, k, "soft-shift", clean, warp(clean[k], dy, dx), dy, dx


def run():
    rows = []
    for tag, k, typ, data, shifted, dy, dx in variants():
        originals = {v.name: v for v in prepare(data, 192, aligned=True)}
        test = {**data, k: shifted}
        for method in ["auto", "subpixel"]:
            row = dict(
                tag=tag,
                view=k,
                typ=typ,
                method=method,
                dy=dy,
                dx=dx,
                status="rejected",
                applied=False,
                error_px="",
                mask_px="",
                rgb_mae="",
                reason="",
            )
            rows.append(row)
            try:
                if method == "auto":
                    views, info = register_views(prepare(test, 192, aligned=True))
                else:
                    views, info = prepare_registered(test, 192)
            except ValueError as e:
                row["reason"] = str(e)
                continue
            totals = info.get("total_shifts_yx", info["shifts_yx"])
            err = max(
                np.max(np.abs(np.asarray(p) + ([dy, dx] if camera == k else [0, 0])))
                for camera, p in totals.items()
            )
            mismatch = sum((v.mask ^ originals[v.name].mask).sum() for v in views)
            v = next(v for v in views if v.name == k)
            overlap = v.mask & originals[k].mask
            mae = abs(v.rgb[overlap].astype(float) - originals[k].rgb[overlap]).mean()
            row.update(
                status="accepted",
                applied=bool(info.get("subpixel_yx")),
                error_px=err,
                mask_px=mismatch,
                rgb_mae=mae,
            )
    with (dest / "stress.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for typ in Counter(r["typ"] for r in rows):
        for method in ["auto", "subpixel"]:
            group = [r for r in rows if r["method"] == method and r["typ"] == typ]
            ok = [r for r in group if r["status"] == "accepted"]
            print(
                typ,
                method,
                len(ok),
                "/",
                len(group),
                sum(r["applied"] for r in ok),
                np.round(
                    [
                        max(r["error_px"] for r in ok),
                        sum(r["mask_px"] for r in ok),
                        np.mean([r["rgb_mae"] for r in ok]),
                    ],
                    5,
                )
                if ok
                else "-",
                flush=True,
            )


if __name__ == "__main__":
    run()
