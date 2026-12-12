"""Check a frozen Clay proposal against a candidate cavity module."""

import sys

from band_unseen import dst
from basin_fresh import Mesh, basin, fixture, out, pics, viewsculpt

from viewsculpt.images import prepare
from viewsculpt.metrics import score


def run(tag):
    source = (
        dst / f"{tag}.glb"
        if tag in ["tripod", "planter", "cabinet"]
        else out / f"{tag}-before.glb"
    )
    m = Mesh.load(source)
    o = fixture(tag)
    views = prepare(pics(o), 192, aligned=True)
    try:
        b, report = basin.checked(m, views)
    except ValueError as exc:
        b = m
        report = dict(selected=False, reason=str(exc))
    print(tag, report, flush=True)
    print(
        [
            score(o.render("top", 192), item.render("top", 192))["depth_mae"]
            for item in (m, b)
        ],
        flush=True,
    )
    if "/shell/final/isolate/" in viewsculpt.__file__:
        dest = out.parents[1] / "shell/release"
        viewsculpt.Result(
            b,
            dict(
                basin=report,
                stage="final stage replay",
                source=str(source.relative_to(out.parents[1])),
            ),
        ).save(dest / f"{tag}.glb")


if __name__ == "__main__":
    for tag in sys.argv[1:]:
        run(tag)
