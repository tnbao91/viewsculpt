"""Validate reconstruction options, prepare views and obtain prediction maps."""

import os
from dataclasses import dataclass

import numpy as np

from .images import View, prepare
from .registration import register_views
from .subpixel import prepare_registered


@dataclass
class PreparedInputs:
    views: list[View]
    source_views: list[View]
    registration: dict | None
    pigment: dict | None
    shadow_data: object | None


def prepare_inputs(
    images,
    *,
    size,
    masks,
    aligned,
    auto_align,
    subpixel,
    fusion,
    thickness,
    carve,
    steps,
    detail,
    tiles,
    cavity_fraction,
    model,
    cache,
    estimate_albedo,
    shadow_lights,
    shadow_opposite,
    separate_paint,
):
    from .. import predict

    registration = pigment = shadow_data = None
    if cavity_fraction is not None and (
        fusion != "clay" or not 0 < cavity_fraction < 1
    ):
        raise ValueError("cavity_fraction requires clay and a value between 0 and 1")
    if any(not isinstance(x, int) for x in (size, steps, tiles)):
        raise ValueError("size, steps and tiles must be integers")
    if not (
        48 <= size <= 512
        and 0 <= steps <= 50
        and 1 <= tiles <= 4
        and 0 <= detail <= 2
        and 0 < thickness <= 3
        and 0 <= carve <= 1
    ):
        raise ValueError("Invalid reconstruction options")
    if subpixel:
        views, registration = prepare_registered(images, size, masks)
    elif isinstance(images, (list, tuple)) and images and isinstance(images[0], View):
        views = [View(v.name, v.rgb, v.mask, v.normal, v.depth) for v in images]
        if not any(v.name == "front" for v in views):
            raise ValueError("Missing front")
        if len({v.name for v in views}) != len(views):
            raise ValueError("Repeated view")
    else:
        views = prepare(images, size, masks, aligned)
    if fusion not in ("standard", "classic", "support", "clay", "sweep"):
        raise ValueError("Unknown fusion mode")
    if fusion in ("support", "clay", "sweep"):
        if not aligned or not {"front", "back", "left", "right", "top"}.issubset(
            v.name for v in views
        ):
            raise ValueError(
                "Sweep needs aligned front, back, left, right and top views"
                if fusion == "sweep"
                else "Support fusion needs aligned front, back, left, right and top views"
            )
        if thickness != 1 or carve != 1:
            raise ValueError(
                "Sweep needs thickness and carve at 1"
                if fusion == "sweep"
                else "Support fusion uses measured depths. Leave thickness and carve at 1"
            )
    model = os.getenv("VIEWSCULPT_MODEL") if model == "auto" else model
    if fusion == "sweep":
        model = None
    for view in views:
        if (
            view.mask.shape != (size, size)
            or view.rgb.shape != (size, size, 3)
            or not view.mask.any()
        ):
            raise ValueError("Incompatible view size or mask")
    if auto_align and not subpixel:
        views, registration = register_views(views)
    if estimate_albedo:
        if (
            not aligned
            or fusion != "standard"
            or len(views) < 3
            or shadow_lights is not None
        ):
            raise ValueError(
                "Albedo estimation needs at least three aligned standard views without shadow encoding"
            )
    if shadow_opposite is not None and shadow_lights is None:
        raise ValueError("shadow_opposite requires shadow_lights")
    if shadow_lights is not None:
        from ..geometry.shadow import observations

        if (
            fusion != "standard"
            or not aligned
            or auto_align
            or {q.name for q in views} != {"front", "left", "back", "right", "top"}
        ):
            raise ValueError(
                "Calibrated shadows require five pre-aligned standard views"
            )
        shadow_data = observations(views, shadow_lights, shadow_opposite)
    if separate_paint:
        if fusion != "clay":
            raise ValueError("Paint separation requires clay fusion")
        from ..appearance.pigment import separate

    if separate_paint or auto_align:
        # Fix reduction order across dictionary, CLI and prepared view inputs.
        order = ("front", "left", "back", "right", "top", "bottom")
        views = sorted(views, key=lambda v: order.index(v.name))
    source_views = views
    if separate_paint:
        views, pigment = separate(views)
    for view in views:
        if model and view.normal is None:
            predict(view, model, tiles, cache)
        for x, shape in [(view.normal, (size, size, 3)), (view.depth, (size, size))]:
            if x is not None and (x.shape != shape or not np.isfinite(x).all()):
                raise ValueError("Invalid prediction map")
    return PreparedInputs(views, source_views, registration, pigment, shadow_data)
