"""Legacy flat module names used by older clients and research scripts."""

import sys
from importlib import import_module
from pathlib import Path

import viewsculpt

_MODULES = {
    "inputs": "images registration subpixel",
    "mesh": "topology surface unlit",
    "evaluation": "metrics",
    "appearance": "coloring pigment albedo",
    "fusion": "multiview support occlusion clay clay_grid clay_math sweep tracks branches limbs correspondence",
    "refinement": "clay_finish refine fairing relief normal_fit inverse detail face_detail polish envelope extremity planar seams reattach stereo_relief vessel_refine",
    "geometry": "volume arches axes basin cap_profile caps contour crossbar curve curved_parts deep elliptic faceted filament fillet footprint_pair grip grooves hanging imprint inner junction keybed legtrace lighting_profile linear_edges matching meridian open_arc paired_posts partition radial recess revolution rim_depth round_profile sections shadow shadow_depth shell underframe vessel vessel_rings wall well",
}


def register():
    """Expose archived imports only to the research launcher and its test suite."""
    package = viewsculpt
    legacy = str(Path(__file__).resolve().parent)
    if legacy in package.__path__:
        return
    package.__path__.append(legacy)
    from viewsculpt.geometry import _build
    from viewsculpt.geometry.volume import construct
    from viewsculpt.inputs.images import View, prepare
    from viewsculpt.inputs.registration import register_views
    from viewsculpt.inputs.subpixel import prepare_registered
    from viewsculpt.mesh import Mesh
    from viewsculpt.refinement.refine import paint, refine
    from viewsculpt.result import Result

    for obj in (
        _build,
        construct,
        View,
        prepare,
        register_views,
        prepare_registered,
        Mesh,
        paint,
        refine,
        Result,
    ):
        setattr(package, obj.__name__, obj)
    for group, names in _MODULES.items():
        for name in names.split():
            module = import_module(f".{group}.{name}", package.__name__)
            sys.modules[f"{package.__name__}.{name}"] = module
            # The legacy refine attribute is a function exported by the API.
            if name != "refine":
                setattr(package, name, module)
