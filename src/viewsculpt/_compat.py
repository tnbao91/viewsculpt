"""Legacy flat module names used by older clients and research scripts."""

import sys
from importlib import import_module

_MODULES = {
    "inputs": "images registration subpixel",
    "inference": "coreml",
    "mesh": "topology surface unlit",
    "evaluation": "metrics",
    "appearance": "coloring pigment albedo",
    "fusion": "multiview support occlusion clay clay_grid clay_math sweep tracks branches limbs correspondence",
    "refinement": "clay_finish refine fairing relief normal_fit inverse detail face_detail polish envelope extremity planar seams reattach stereo_relief vessel_refine",
    "geometry": "volume arches axes basin cap_profile caps contour crossbar curve curved_parts deep elliptic faceted filament fillet footprint_pair grip grooves hanging imprint inner junction keybed legtrace lighting_profile linear_edges matching meridian open_arc paired_posts partition radial recess revolution rim_depth round_profile sections shadow shadow_depth shell underframe vessel vessel_rings wall well",
}


def register():
    package = sys.modules[__package__]
    for group, names in _MODULES.items():
        for name in names.split():
            module = import_module(f".{group}.{name}", __package__)
            sys.modules[f"{__package__}.{name}"] = module
            # The legacy refine attribute is a function exported by the API.
            if name != "refine":
                setattr(package, name, module)
