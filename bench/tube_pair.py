from tube_cases import pics, plot, ref, review, samples, verify

from viewsculpt import prepare
from viewsculpt.clay import measure
from viewsculpt.sweep import seeds, tube

for tag in ["double", "curl", "tilt", "wide", "edge", "oval"]:
    obj = ref(tag)
    vs = prepare(pics(obj), 192, aligned=True)
    paths, r = seeds(vs)
    print(tag, len(paths), r, flush=True)
    for h in (1, 2, 5):
        try:
            m, info = tube(vs, h, paths, r)
            print(
                tag,
                h,
                round(measure(m, vs)),
                verify(m, None),
                review(m, dict(samples(obj))).round(4),
                flush=True,
            )
            if tag == "double":
                plot(
                    f"tubes/double-{h}.png",
                    {"Ref": obj, "Fit": m},
                    ["front", "left", "top", 37, -45],
                    True,
                )
        except ValueError as e:
            print(tag, h, e, flush=True)
