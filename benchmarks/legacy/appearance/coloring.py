"""Resolve vertex colors and record the selected color source."""

import numpy as np


def vertex_colors(v, f, inputs, extra, *, color, relative_color, estimate_albedo):
    from .. import paint

    source_views = inputs.source_views
    if relative_color:
        from .pigment import relative_views

        pigment = inputs.pigment
        if pigment["changed"]:
            source_views = relative_views(source_views, inputs.views)
        extra["relative_color"] = dict(applied=bool(pigment["changed"]), base_level=180)
    colors = None
    if estimate_albedo:
        from .albedo import solve as diffuse

        try:
            colors, extra["albedo"] = diffuse(
                v, f, sorted(source_views, key=lambda view: view.name)
            )
        except (ValueError, np.linalg.LinAlgError) as exc:
            extra["albedo"] = dict(selected=False, reason=str(exc)[:180])
    if color and colors is None:
        if extra.get("sections", {}).get("method") == "pigment":
            from ..geometry.matching import material_colors

            colors = material_colors(v, source_views, extra["sections"]["boxes"])
            extra["sections"]["palette"] = colors is not None
        if colors is None:
            colors = paint(v, f, source_views)
    return colors
