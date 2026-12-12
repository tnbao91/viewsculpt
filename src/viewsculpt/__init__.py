"""ViewSculpt. The public API accepts one isolated object or calibrated views."""

import json
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .coreml import predict
from .images import View, prepare
from .mesh import Mesh
from .refine import paint, refine
from .registration import register_views
from .subpixel import prepare_registered
from .volume import construct

__all__ = [
    "Mesh",
    "View",
    "Result",
    "reconstruct",
    "prepare",
    "prepare_registered",
    "predict",
    "register_views",
]


@dataclass
class Result:
    mesh: Mesh
    report: dict

    def section_alternatives(self):
        """Yield uncolored one-to-one interpretations when the input is ambiguous."""
        from .matching import checked_mesh

        for boxes in self.report.get("sections", {}).get("alternatives", []):
            yield checked_mesh(boxes, self.report["size"])

    def save(self, path, *, unlit=False, flat=False):
        path = Path(path)
        if path.suffix.lower() != ".glb":
            raise ValueError("Output must be a .glb")
        path.parent.mkdir(parents=True, exist_ok=True)
        self.mesh.save(path, unlit=unlit, flat=flat, srgb="albedo" in self.report)
        path.with_suffix(".json").write_text(
            json.dumps(self.report, indent=2, allow_nan=False)
        )
        return path


def reconstruct(
    images,
    *,
    size=256,
    masks=None,
    aligned=False,
    model="auto",
    tiles=1,
    steps=4,
    detail=1.0,
    thickness=1.0,
    carve=1.0,
    color=False,
    cache=None,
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
    normalized to a two-unit square. Set model=None to force CPU-only mode.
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
        auto_align = True
    if auto_align:
        aligned = True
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
        color = True
    if shadow_opposite is not None and shadow_lights is None:
        raise ValueError("shadow_opposite requires shadow_lights")
    if shadow_lights is not None:
        from .shadow import observations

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
    if relative_color:
        separate_paint = color = True
    if separate_paint:
        if fusion != "clay":
            raise ValueError("Paint separation requires clay fusion")
        from .pigment import separate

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
    if fusion == "sweep":
        from .sweep import fit

        obj, report = fit(views)
        v, f, history, extra = (
            obj.vertices * (size / 2),
            obj.faces,
            [],
            dict(fusion="sweep", sweep=report),
        )
    elif fusion == "clay":
        from .clay import choose

        if any(v.normal is None or v.depth is None for v in views):
            raise ValueError("Clay requires depth and normals for every view")

        def build(mode):
            return _build(views, size, steps, detail, thickness, carve, mode, True)

        v, f, history, extra = choose(views, build)
        from .basin import solve

        try:
            corrected, extra["basin"] = solve(Mesh(v * 2 / size, f), views)
            v, f = corrected.vertices * (size / 2), corrected.faces
        except (ValueError, np.linalg.LinAlgError) as exc:
            extra["basin"] = dict(selected=False, reason=str(exc)[:180])
        if 2 * len(v) == len(f):
            from .grip import refine as refine_grip

            try:
                corrected, extra["grip"] = refine_grip(Mesh(v * 2 / size, f), views)
                v = corrected.vertices * (size / 2)
            except (ValueError, np.linalg.LinAlgError) as exc:
                extra["grip"] = dict(selected=False, reason=str(exc)[:180])
            else:
                from .wall import refine as refine_wall

                try:
                    wall, extra["wall"] = refine_wall(
                        corrected, views, extra["grip"]["parameters"]
                    )
                    v = wall.vertices * (size / 2)
                except (ValueError, np.linalg.LinAlgError) as exc:
                    extra["wall"] = dict(selected=False, reason=str(exc)[:180])
        from .imprint import refine as refine_imprint

        try:
            imprint, extra["imprint"] = refine_imprint(Mesh(v * 2 / size, f), views)
            v = imprint.vertices * (size / 2)
        except (ValueError, np.linalg.LinAlgError) as exc:
            extra["imprint"] = dict(selected=False, reason=str(exc)[:180])
        if 2 * len(v) == len(f):
            from .junction import refine as refine_junction

            try:
                joined, extra["junction"] = refine_junction(
                    Mesh(v * 2 / size, f), views
                )
                v = joined.vertices * (size / 2)
            except (ValueError, np.linalg.LinAlgError) as exc:
                extra["junction"] = dict(selected=False, reason=str(exc)[:180])
            if not extra["junction"]["selected"] and not extra["imprint"]["selected"]:
                from .reattach import refine as reattach

                try:
                    rebuilt, extra["reattach"] = reattach(Mesh(v * 2 / size, f), views)
                    v, f = rebuilt.vertices * (size / 2), rebuilt.faces
                except (ValueError, np.linalg.LinAlgError) as exc:
                    extra["reattach"] = dict(selected=False, reason=str(exc)[:180])
        if not extra["basin"]["selected"]:
            from .well import refine as refine_well

            try:
                hollow, extra["well"] = refine_well(
                    Mesh(v * 2 / size, f), views, cavity_fraction
                )
                v, f = hollow.vertices * (size / 2), hollow.faces
            except (ValueError, np.linalg.LinAlgError) as exc:
                extra["well"] = dict(selected=False, reason=str(exc)[:180])
        else:
            extra["well"] = dict(
                selected=False, reason="Earlier cavity reconstruction selected"
            )
        if cavity_fraction is not None and not extra["well"]["selected"]:
            raise ValueError("Cannot apply cavity_fraction: " + extra["well"]["reason"])
        if not any(
            extra.get(key, {}).get("selected")
            for key in ("basin", "grip", "imprint", "junction", "reattach", "well")
        ):
            from .curve import refine as refine_curve

            try:
                curved, extra["curve"] = refine_curve(Mesh(v * 2 / size, f), views)
                v, f = curved.vertices * (size / 2), curved.faces
            except (ValueError, np.linalg.LinAlgError) as exc:
                extra["curve"] = dict(selected=False, reason=str(exc)[:180])
            if not extra["curve"]["selected"]:
                from .contour import refine as refine_contour

                try:
                    outlined, extra["contour"] = refine_contour(
                        Mesh(v * 2 / size, f), views
                    )
                    v = outlined.vertices * (size / 2)
                except (ValueError, np.linalg.LinAlgError) as exc:
                    extra["contour"] = dict(selected=False, reason=str(exc)[:180])
                from .recess import refine as refine_recess

                try:
                    inset, extra["recess"] = refine_recess(Mesh(v * 2 / size, f), views)
                    v, f = inset.vertices * (size / 2), inset.faces
                except (ValueError, np.linalg.LinAlgError) as exc:
                    extra["recess"] = dict(selected=False, reason=str(exc)[:180])
                if not extra["recess"]["selected"]:
                    from .keybed import refine as refine_keybed

                    try:
                        controls, extra["keybed"] = refine_keybed(
                            Mesh(v * 2 / size, f), views
                        )
                        if extra["keybed"]["selected"]:
                            v = controls.vertices * (size / 2)
                    except (ValueError, np.linalg.LinAlgError) as exc:
                        extra["keybed"] = dict(selected=False, reason=str(exc)[:180])
                    if extra["keybed"]["selected"]:
                        from .caps import refine as refine_caps

                        try:
                            adjusted, extra["caps"] = refine_caps(
                                controls, views, extra["keybed"]
                            )
                            v = adjusted.vertices * (size / 2)
                        except (ValueError, np.linalg.LinAlgError) as exc:
                            extra["caps"] = dict(selected=False, reason=str(exc)[:180])
                    else:
                        from .partition import refine as refine_partition

                        try:
                            divided, extra["partition"] = refine_partition(
                                Mesh(v * 2 / size, f), views
                            )
                            v, f = divided.vertices * (size / 2), divided.faces
                        except (ValueError, np.linalg.LinAlgError) as exc:
                            extra["partition"] = dict(
                                selected=False, reason=str(exc)[:180]
                            )
                        if not extra["partition"]["selected"]:
                            from .fillet import refine as refine_fillet

                            try:
                                leveled, extra["fillet"] = refine_fillet(
                                    Mesh(v * 2 / size, f), views
                                )
                                if extra["fillet"]["selected"]:
                                    v = leveled.vertices * (size / 2)
                            except (ValueError, np.linalg.LinAlgError) as exc:
                                extra["fillet"] = dict(
                                    selected=False, reason=str(exc)[:180]
                                )
    elif (
        fusion == "standard"
        and aligned
        and steps
        and thickness == 1
        and carve == 1
        and len(views) == 5
        and {q.name for q in views} == {"front", "left", "right", "back", "top"}
        and all(q.depth is not None and q.normal is not None for q in views)
    ):
        try:
            from igl.predicates import find_self_intersections as _intersections  # noqa: F401
        except ImportError:
            v, f, history, extra = _build(
                views, size, steps, detail, thickness, carve, fusion, check_surface
            )
            extra["multiview"] = dict(
                selected="standard", reason="Requires viewsculpt[surface]"
            )
        else:
            from . import polish
            from .multiview import choose as choose_surface

            material = polish.settings(views) if detail == 1.0 else None
            effective = material["detail"] if material else detail

            def candidate(mode):
                return _build(
                    views, size, steps, effective, thickness, carve, mode, True
                )

            surface = choose_surface(
                views,
                size,
                candidate,
                steps=steps,
                detail=effective,
                textured=bool(material and effective == 0),
            )
            if material:
                surface = polish.finish(surface, views, size, material)
            if detail == 1.0:
                from .extremity import finish as recover_extremities
                from .planar import finish as restore_planes

                surface = recover_extremities(surface, views, size)
                surface = restore_planes(surface, views, size)
            v, f, history, extra = surface
    else:
        elliptic = None
        posts = None
        if (
            aligned
            and steps
            and fusion == "standard"
            and detail == thickness == carve == 1
            and shadow_lights is None
            and 96 <= size <= 320
        ):
            from .elliptic import evidence

            facets = {}
            overlap = evidence(views, facets=facets)
            if overlap is not None:
                elliptic = facets or {"top_iou": overlap}
            elif {v.name for v in views} == {
                "front",
                "back",
                "left",
                "right",
                "top",
            } and all(v.depth is None and v.normal is None for v in views):
                posts = {}
        v, f, history, extra = _build(
            views,
            size,
            steps,
            detail,
            thickness,
            carve,
            fusion,
            check_surface,
            elliptic=elliptic,
            posts=posts,
        )
    if (
        fusion == "standard"
        and aligned
        and steps
        and detail == thickness == carve == 1
        and shadow_lights is None
        and len(views) == 5
        and {q.name for q in views} == {"front", "left", "right", "back", "top"}
    ):
        from .sections import finish as fit_sections

        result, report = fit_sections(
            Mesh((v * 2 / size).astype("f").astype(float), f), views
        )
        extra["sections"] = report
        if report["selected"]:
            v, f = result.vertices * (size / 2), result.faces
            if "multiview" in extra:
                extra["multiview"]["mask_errors"] = report["mask_errors"]
        else:
            from .filament import finish as recover_links

            fixed, link = recover_links(result, views)
            extra["links"] = link
            if link["selected"]:
                v, f = fixed.vertices * (size / 2), fixed.faces
                if "multiview" in extra:
                    for key in ("parts", "handles", "mask_errors"):
                        extra["multiview"][key] = link[key]
    if shadow_lights is not None:
        from .shadow import apply as fit_shadows

        b, report = fit_shadows(
            Mesh((v * 2 / size).astype("f").astype(float), f), views, shadow_data
        )
        extra["shadow"] = report
        if report["selected"]:
            v, f = b.vertices * (size / 2), b.faces
            if "multiview" in extra:
                extra["multiview"]["mask_errors"] = report["mask_errors"]
    if auto_align:
        extra["registration"] = registration
    if separate_paint:
        extra["paint_separation"] = pigment
    if relative_color:
        from .pigment import relative_views

        if pigment["changed"]:
            source_views = relative_views(source_views, views)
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
            from .matching import material_colors

            colors = material_colors(v, source_views, extra["sections"]["boxes"])
            extra["sections"]["palette"] = colors is not None
        if colors is None:
            colors = paint(v, f, source_views)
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


def _build(
    views,
    size,
    steps,
    detail,
    thickness,
    carve,
    fusion,
    check_surface,
    *,
    elliptic=None,
    posts=None,
):
    extra = {"fusion": fusion} if fusion != "standard" else {}
    if fusion == "joint":
        from .multiview import construct as joint

        v, f = joint(views, size, extra)
    elif fusion == "tracks":
        from .tracks import construct_tracks

        v, f, extra["tracks"] = construct_tracks(views, size)
    elif fusion == "limbs":
        from .limbs import route
        from .support import construct_support

        info = route(views)
        if info is None:
            raise ValueError("No sustained limb separation")
        v, f = construct_support(views, size, limbs=info)
        extra["limbs"] = info
    elif fusion == "connection":
        from .support import construct_support

        v, f = construct_support(views, size, bridge=extra)
    elif fusion == "dominant":
        from .clay import dominant
        from .support import construct_support

        v, f = construct_support(views, size, stable=True)
        main, extra["cleanup"] = dominant(Mesh(v * 2 / size, f), views)
        v, f = main.vertices * (size / 2), main.faces
    elif fusion == "bilateral":
        from .support import construct_support

        v, f = construct_support(views, size, bilateral=True)
    elif fusion in ("support", "occlusion"):
        from .support import construct_support

        v, f = construct_support(views, size, extra, occlusion=fusion == "occlusion")
    elif fusion == "branches":
        from .branches import proposal

        info = proposal(views)
        if info is None:
            raise ValueError("No sustained split in two projections")
        extra["branches"] = info
        copied = [View(s.name, s.rgb, s.mask, s.normal, s.depth) for s in views]
        v, f = construct(copied, size, thickness, carve, branches=info)
    elif posts is not None:
        from .linear_edges import eligible

        linear = eligible(views)
        v, f = construct(
            views, size, thickness, carve, posts=posts, linear=bool(linear)
        )
        if linear:
            extra["linear_edges"] = linear
            detail = 0.0
        if posts:
            extra["paired_posts"] = posts
    elif elliptic is not None:
        v, f = construct(views, size, thickness, carve, elliptic=elliptic)
        extra["elliptic"] = elliptic
    else:
        v, f = construct(views, size, thickness, carve)
    initial = v
    # The swept candidate already fits the image contours directly. Moving it
    # toward a single depth layer here would weld overlapping branches again.
    if fusion in ("tracks", "bilateral", "limbs"):
        history = []
    else:
        # The panel profile already includes image-based relief. Fitting
        # the global lighting residual again can emboss fabric texture.
        if posts and posts.get("rounded"):
            detail *= 0.21 if posts.get("creases") else 0.0
        v, history = refine(v, f, views, steps, detail)
    if check_surface:
        from .surface import guard

        normalized, extra["surface"] = guard(initial * 2 / size, v * 2 / size, f)
        v = normalized * (size / 2)
    return v, f, history, extra
