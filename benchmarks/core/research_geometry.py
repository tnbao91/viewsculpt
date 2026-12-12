"""Orchestrate view preparation, surface reconstruction and coloring."""

from viewsculpt.appearance.coloring import vertex_colors
from viewsculpt.geometry import reconstruct_geometry
from viewsculpt.inputs import prepare_inputs
from viewsculpt.mesh import Mesh
from viewsculpt.result import Result


def reconstruct(
    images,
    *,
    size=256,
    masks=None,
    aligned=False,
    tiles=1,
    steps=4,
    detail=1.0,
    thickness=1.0,
    carve=1.0,
    color=False,
    model=None,
    check_surface=False,
    fusion="standard",
    separate_paint=False,
    relative_color=False,
    auto_align=False,
    subpixel=False,
    cavity_fraction=None,
    shadow_lights=None,
    shadow_opposite=None,
    estimate_albedo=False,
):
    """Convert RGB(A) images or prepared View objects into an orthographic mesh.

    Standard compares two surface candidates when five aligned views include
    normals and depths, libigl is available, steps are enabled and thickness
    and carve are 1. At default detail, it also repairs thin projections
    and flattens box faces supported by orthogonal contours. Use classic to keep the previous volume path.
    Front is +Z. Additional named views use the same scale. Coordinates are
    normalized to a two-unit square.
    Sweep fits a ring with an optional narrow gap, or two joined rings, on CPU.
    Experimental support and clay modes need five aligned normal and depth maps.
    Clay assumes shared camera-relative lighting and a uniform material. It enables
    check_surface, which uses libigl to detect degenerate or crossing triangles.
    For clay with sparse colored markings, separate_paint estimates relative
    pigment gains before prediction. Supplied maps and vertex colors retain
    their original sources. relative_color requests vertex color with estimated
    lighting removed, enabling paint separation and color output. Falls back to
    the original colors when separation is inconclusive.
    auto_align registers small integer translations on five or six square
    canvases at a common scale. It implies aligned=True.
    subpixel=True includes auto_align and uses original RGBA images to
    undo verified bilinear fractional shifts before thresholding alpha.
    estimate_albedo enables relative diffuse vertex colors for aligned standard
    views under a shared camera-relative lamp. Unknown absolute brightness is
    normalized to unit peak illumination. Check report["albedo"] for fallback.
    For aligned standard views, shadow_lights=(name, dx, dy) identifies two
    calibrated opposing directional lights. Slopes point toward the first
    light in image pixels per depth pixel (right and down positive). Supply
    shadow_opposite as a second matching image or use red/blue exposures
    in one image. Intended for matte, flat-bottomed straight-walled wells.
    For an unresolved cylindrical cavity with a detected lip in clay mode,
    cavity_fraction specifies rim-to-floor depth divided by object height.
    Without a measurement this branch assumes uniform wall and base thickness.
    See report["well"] for selection and the source of depth.
    report["partition"] records inferred parallel dividers and the assumed
    depth and height when the interior is rebuilt.
    When available, report["caps"] describes a subsequent local bevel fit.
    For recessed controls at 192 px, report["keybed"] records whether a
    depth prior was applied. Orthographic views may hide straight walls.
    """
    if model is not None:
        raise ValueError("Historical geometry experiments require precomputed maps")
    auto_align = auto_align or subpixel
    aligned = aligned or auto_align
    separate_paint = separate_paint or relative_color
    color = color or relative_color or estimate_albedo

    inputs = prepare_inputs(
        images,
        size=size,
        masks=masks,
        aligned=aligned,
        auto_align=auto_align,
        subpixel=subpixel,
        fusion=fusion,
        thickness=thickness,
        carve=carve,
        steps=steps,
        detail=detail,
        tiles=tiles,
        cavity_fraction=cavity_fraction,
        estimate_albedo=estimate_albedo,
        shadow_lights=shadow_lights,
        shadow_opposite=shadow_opposite,
        separate_paint=separate_paint,
    )
    views = inputs.views
    v, f, history, extra = reconstruct_geometry(
        views,
        size=size,
        steps=steps,
        detail=detail,
        thickness=thickness,
        carve=carve,
        fusion=fusion,
        aligned=aligned,
        check_surface=check_surface,
        cavity_fraction=cavity_fraction,
        shadow_data=inputs.shadow_data,
    )
    if auto_align:
        extra["registration"] = inputs.registration
    if separate_paint:
        extra["paint_separation"] = inputs.pigment
    colors = vertex_colors(
        v,
        f,
        inputs,
        extra,
        color=color,
        relative_color=relative_color,
        estimate_albedo=estimate_albedo,
    )
    mesh = Mesh(v * 2 / size, f, colors)
    return Result(
        mesh,
        dict(
            size=size,
            views=[s.name for s in views],
            vertices=len(v),
            triangles=len(f),
            selected_step=min(history, key=lambda h: h["cost"])["step"]
            if history
            else 0,
            normal_views=[s.name for s in views if s.normal is not None],
            depth_views=[s.name for s in views if s.depth is not None],
            steps=steps,
            tiles=tiles,
            carve=carve,
            detail=detail,
            thickness=thickness,
            color=color,
            aligned=aligned,
            trace=history,
            **extra,
        ),
    )
