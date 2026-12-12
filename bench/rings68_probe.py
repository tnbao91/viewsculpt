from vessel67_cases import images, viewsculpt
from vessel67_stress import scene

from viewsculpt.revolution import profile
from viewsculpt.vessel import fit, frustum, lathe
from viewsculpt.vessel_rings import layout

patterns = {
    "even": [[0.5], [0.5]],
    "thirds": [[1 / 3, 2 / 3]] * 2,
    "near-rim": [[0.1], [0.9]],
    "inner": [[0.5], []],
    "edge": [[0.04, 0.96]] * 2,
}


def probe(key, vs):
    params = frustum(profile(vs)[1])
    o, c, raw = layout(vs, params, lathe)
    print(key, o, round(c, 3), round(raw, 3), flush=True)
    for inner in [tuple(1 - t for t in reversed(o)) if o else (0.5,), ()]:
        info = {}
        fit(vs, params, info, outer=o, inner=inner)
        print(
            key,
            inner,
            info["depth"],
            *[round(info[k], 3) for k in ["fit", "holdout", "alt_error"]],
            flush=True,
        )


if __name__ == "__main__":
    for k, p in patterns.items():
        for depth in [45, 123]:
            probe(k + str(depth), scene(depth, p))
    for t in ["fresh-long-rings", "fresh-low-rings", "mist", "cup"]:
        probe(t, viewsculpt.prepare(images(t), 192, aligned=True))
