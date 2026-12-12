"""Apply ordered, conditional shape corrections to a selected clay mesh."""

import numpy as np

from ..mesh import Mesh


def finish(v, f, views, size, extra, cavity_fraction):
    """Update the selection report in place and return geometry in pixel units."""
    from ..geometry.basin import solve

    try:
        corrected, extra["basin"] = solve(Mesh(v * 2 / size, f), views)
        v, f = corrected.vertices * (size / 2), corrected.faces
    except (ValueError, np.linalg.LinAlgError) as exc:
        extra["basin"] = dict(selected=False, reason=str(exc)[:180])
    if 2 * len(v) == len(f):
        from ..geometry.grip import refine as refine_grip

        try:
            corrected, extra["grip"] = refine_grip(Mesh(v * 2 / size, f), views)
            v = corrected.vertices * (size / 2)
        except (ValueError, np.linalg.LinAlgError) as exc:
            extra["grip"] = dict(selected=False, reason=str(exc)[:180])
        else:
            from ..geometry.wall import refine as refine_wall

            try:
                wall, extra["wall"] = refine_wall(
                    corrected, views, extra["grip"]["parameters"]
                )
                v = wall.vertices * (size / 2)
            except (ValueError, np.linalg.LinAlgError) as exc:
                extra["wall"] = dict(selected=False, reason=str(exc)[:180])
    from ..geometry.imprint import refine as refine_imprint

    try:
        imprint, extra["imprint"] = refine_imprint(Mesh(v * 2 / size, f), views)
        v = imprint.vertices * (size / 2)
    except (ValueError, np.linalg.LinAlgError) as exc:
        extra["imprint"] = dict(selected=False, reason=str(exc)[:180])
    if 2 * len(v) == len(f):
        from ..geometry.junction import refine as refine_junction

        try:
            joined, extra["junction"] = refine_junction(Mesh(v * 2 / size, f), views)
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
        from ..geometry.well import refine as refine_well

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
        from ..geometry.curve import refine as refine_curve

        try:
            curved, extra["curve"] = refine_curve(Mesh(v * 2 / size, f), views)
            v, f = curved.vertices * (size / 2), curved.faces
        except (ValueError, np.linalg.LinAlgError) as exc:
            extra["curve"] = dict(selected=False, reason=str(exc)[:180])
        if not extra["curve"]["selected"]:
            from ..geometry.contour import refine as refine_contour

            try:
                outlined, extra["contour"] = refine_contour(
                    Mesh(v * 2 / size, f), views
                )
                v = outlined.vertices * (size / 2)
            except (ValueError, np.linalg.LinAlgError) as exc:
                extra["contour"] = dict(selected=False, reason=str(exc)[:180])
            from ..geometry.recess import refine as refine_recess

            try:
                inset, extra["recess"] = refine_recess(Mesh(v * 2 / size, f), views)
                v, f = inset.vertices * (size / 2), inset.faces
            except (ValueError, np.linalg.LinAlgError) as exc:
                extra["recess"] = dict(selected=False, reason=str(exc)[:180])
            if not extra["recess"]["selected"]:
                from ..geometry.keybed import refine as refine_keybed

                try:
                    controls, extra["keybed"] = refine_keybed(
                        Mesh(v * 2 / size, f), views
                    )
                    if extra["keybed"]["selected"]:
                        v = controls.vertices * (size / 2)
                except (ValueError, np.linalg.LinAlgError) as exc:
                    extra["keybed"] = dict(selected=False, reason=str(exc)[:180])
                if extra["keybed"]["selected"]:
                    from ..geometry.caps import refine as refine_caps

                    try:
                        adjusted, extra["caps"] = refine_caps(
                            controls, views, extra["keybed"]
                        )
                        v = adjusted.vertices * (size / 2)
                    except (ValueError, np.linalg.LinAlgError) as exc:
                        extra["caps"] = dict(selected=False, reason=str(exc)[:180])
                else:
                    from ..geometry.partition import refine as refine_partition

                    try:
                        divided, extra["partition"] = refine_partition(
                            Mesh(v * 2 / size, f), views
                        )
                        v, f = divided.vertices * (size / 2), divided.faces
                    except (ValueError, np.linalg.LinAlgError) as exc:
                        extra["partition"] = dict(selected=False, reason=str(exc)[:180])
                    if not extra["partition"]["selected"]:
                        from ..geometry.fillet import refine as refine_fillet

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
    return v, f
