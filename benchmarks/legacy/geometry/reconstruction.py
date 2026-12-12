"""Select a fusion path and apply geometry corrections in camera pixel units."""

from ..inputs.images import View
from ..mesh import Mesh
from ..refinement.refine import refine
from .volume import construct


def reconstruct_geometry(
    views,
    *,
    size,
    steps,
    detail,
    thickness,
    carve,
    fusion,
    aligned,
    check_surface,
    cavity_fraction,
    shadow_data,
):
    if fusion == "sweep":
        from ..fusion.sweep import fit

        obj, report = fit(views)
        v, f, history, extra = (
            obj.vertices * (size / 2),
            obj.faces,
            [],
            dict(fusion="sweep", sweep=report),
        )
    elif fusion == "clay":
        from ..fusion.clay import choose
        from ..refinement.clay_finish import finish

        if any(v.normal is None or v.depth is None for v in views):
            raise ValueError("Clay requires depth and normals for every view")

        def build(mode):
            return _build(views, size, steps, detail, thickness, carve, mode, True)

        v, f, history, extra = choose(views, build)
        v, f = finish(v, f, views, size, extra, cavity_fraction)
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
            from ..fusion.multiview import choose as choose_surface
            from ..refinement import polish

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
                from ..refinement.extremity import finish as recover_extremities
                from ..refinement.planar import finish as restore_planes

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
            and shadow_data is None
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
        and shadow_data is None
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
    if shadow_data is not None:
        from .shadow import apply as fit_shadows

        b, report = fit_shadows(
            Mesh((v * 2 / size).astype("f").astype(float), f), views, shadow_data
        )
        extra["shadow"] = report
        if report["selected"]:
            v, f = b.vertices * (size / 2), b.faces
            if "multiview" in extra:
                extra["multiview"]["mask_errors"] = report["mask_errors"]
    return v, f, history, extra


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
        from ..fusion.multiview import construct as joint

        v, f = joint(views, size, extra)
    elif fusion == "tracks":
        from ..fusion.tracks import construct_tracks

        v, f, extra["tracks"] = construct_tracks(views, size)
    elif fusion == "limbs":
        from ..fusion.limbs import route
        from ..fusion.support import construct_support

        info = route(views)
        if info is None:
            raise ValueError("No sustained limb separation")
        v, f = construct_support(views, size, limbs=info)
        extra["limbs"] = info
    elif fusion == "connection":
        from ..fusion.support import construct_support

        v, f = construct_support(views, size, bridge=extra)
    elif fusion == "dominant":
        from ..fusion.clay import dominant
        from ..fusion.support import construct_support

        v, f = construct_support(views, size, stable=True)
        main, extra["cleanup"] = dominant(Mesh(v * 2 / size, f), views)
        v, f = main.vertices * (size / 2), main.faces
    elif fusion == "bilateral":
        from ..fusion.support import construct_support

        v, f = construct_support(views, size, bilateral=True)
    elif fusion in ("support", "occlusion"):
        from ..fusion.support import construct_support

        v, f = construct_support(views, size, extra, occlusion=fusion == "occlusion")
    elif fusion == "branches":
        from ..fusion.branches import proposal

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
        from ..mesh.surface import guard

        normalized, extra["surface"] = guard(initial * 2 / size, v * 2 / size, f)
        v = normalized * (size / 2)
    return v, f, history, extra
