"""Isolated Section 3.1 ablation package: native-320x240 CLAHE-only (no Median)."""
from .preproc import CANONICAL_MODE, MODES, POLICY, POLICY_SHA, VERSION, apply_bgr_frame, apply_bgr_clip
from .data import (
    ClaheOnlyCollator,
    ClaheOnlyDataset,
    decode_uniform50_clahe_only,
    require_clahe_only_identity,
    verify_checkpoint_identity,
)

__all__ = [
    "CANONICAL_MODE",
    "MODES",
    "POLICY",
    "POLICY_SHA",
    "VERSION",
    "apply_bgr_frame",
    "apply_bgr_clip",
    "ClaheOnlyDataset",
    "ClaheOnlyCollator",
    "decode_uniform50_clahe_only",
    "require_clahe_only_identity",
    "verify_checkpoint_identity",
]
