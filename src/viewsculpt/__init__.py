"""ViewSculpt. The public API accepts one isolated object or calibrated views."""

from . import _compat

# Compatibility for historical benchmark scripts, including material71_forced.
from .geometry import _build as _build
from .geometry.volume import construct as construct
from .inference.coreml import predict
from .inputs.images import View, prepare
from .inputs.registration import register_views
from .inputs.subpixel import prepare_registered
from .mesh import Mesh
from .pipeline import reconstruct
from .refinement.refine import paint as paint
from .refinement.refine import refine as refine
from .result import Result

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

_compat.register()
