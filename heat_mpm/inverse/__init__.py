"""Inverse physics: estimate scene parameters from object masks of a video (CMA-ES).

Requires the ``inverse`` extra (``pip install 'heatmpm[inverse]'``: cma, Pillow).
"""

from .camera import MaskCamera
from .params import ALIASES, ParamCodec, ParamSpec, apply_params
from .problem import InverseProblem, load_masks
from .silhouette import SilhouetteRenderer, iou

__all__ = [
    "ALIASES",
    "InverseProblem",
    "MaskCamera",
    "ParamCodec",
    "ParamSpec",
    "SilhouetteRenderer",
    "apply_params",
    "iou",
    "load_masks",
]
