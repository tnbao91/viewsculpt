from inverse import calibrate

from viewsculpt.clay_grid import basis as basis
from viewsculpt.clay_grid import deform
from viewsculpt.clay_grid import variation as variation


def refine(
    mesh,
    views,
    levels=(6, 3, 1.5),
    steps=15,
    rate=0.16,
    edge=140,
    regular=0.0,
    fixed=None,
    tv=0,
    constraint=None,
    extra=(),
    light=None,
):
    data = [*calibrate(mesh, views, True), *extra]
    if light is not None:
        data = [
            (*row[:3], *light[view.name]) for row, view in zip(data, views, strict=True)
        ]
    yield from deform(
        mesh, views, data, levels, steps, rate, edge, regular, fixed, tv, constraint
    )
