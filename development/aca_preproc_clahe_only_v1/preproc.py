"""Deterministic native-resolution (320x240) CLAHE-only ablation (Median removed).

Single-factor ablation against both:
  1. Historical control (raw 320x240 -> INTER_AREA 160x120)
  2. Completed Step 1 median_clahe (raw 320x240 -> Median3 -> LAB L CLAHE 3x3 0.8 -> INTER_AREA 160x120)

Pipeline (`mode="clahe_only"`):
  native 320x240 BGR uint8
    -> [NO medianBlur]
    -> BGR -> LAB (OpenCV uint8) -> CLAHE on L channel only (tileGridSize=(3,3), clipLimit=0.8)
    -> LAB -> BGR

Applied identically to both train and validation BEFORE resize; test forbidden.
"""
import hashlib
import json

import cv2
import numpy as np

SOURCE_HW = (240, 320)
CLAHE_TILE_GRID = (3, 3)
CLAHE_CLIP_LIMIT = 0.8
CANONICAL_MODE = "clahe_only"
MODES = ("bypass", "clahe_only")
VERSION = "preproc_3_1_native320x240_lab_clahe_only_3x3_0p8_v1"

POLICY = {
    "version": VERSION,
    "canonical_mode": CANONICAL_MODE,
    "supported_modes": list(MODES),
    "input_shape_hw": list(SOURCE_HW),
    "input_color": "BGR",
    "input_dtype": "uint8",
    "applied_before_resize": True,
    "applied_identically_to_train_and_validation": True,
    "test_access": "forbidden",
    "bypass_rule": "explicit_mode_bypass_never_clipLimit_zero",
    "opencv_version": cv2.__version__,
    "median": {
        "enabled": False,
        "op": None,
        "note": "Median filter intentionally removed for single-factor CLAHE-only ablation",
    },
    "clahe": {
        "op": "cv2.createCLAHE",
        "color_space": "OpenCV_uint8_LAB",
        "target_channel": "L_only",
        "tile_grid_size": list(CLAHE_TILE_GRID),
        "clip_limit": CLAHE_CLIP_LIMIT,
        "bgr_to_lab_code": "cv2.COLOR_BGR2LAB",
        "lab_to_bgr_code": "cv2.COLOR_LAB2BGR",
    },
    "explicit_assumptions": [
        "Removes cv2.medianBlur(ksize=3) from Step 1 median_clahe while keeping LAB L CLAHE (3x3, 0.8) identical",
        "LAB L-channel chosen to avoid per-channel RGB color shifts; OpenCV uint8 LAB L differs from MATLAB float L",
        "OpenCV clipLimit=0.8 scales by tile_pixels/hist_bins with min clip floor and is not equivalent to MATLAB/skimage normalized [0,1] clipLimit=0.8",
        "CLAHE can also amplify local noise; sharpness retention is not assumed to guarantee recognition gain",
        "Single-factor ablation candidate; NOT claimed to be exact original ACA author preprocessing",
    ],
}
POLICY_SHA = hashlib.sha256(
    json.dumps(POLICY, sort_keys=True, separators=(",", ":")).encode("utf-8")
).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def validate_mode(mode):
    require(isinstance(mode, str) and mode in MODES, f"Unsupported clahe_only mode: {mode!r}")


def _make_clahe(clip_limit=CLAHE_CLIP_LIMIT, tile_grid=CLAHE_TILE_GRID):
    require(
        isinstance(clip_limit, (int, float)) and not isinstance(clip_limit, bool) and clip_limit > 0.0,
        "CLAHE clipLimit must be strictly positive; use mode='bypass' for unenhanced input",
    )
    require(
        isinstance(tile_grid, tuple) and len(tile_grid) == 2
        and all(isinstance(v, int) and v >= 1 for v in tile_grid),
        "Invalid CLAHE tileGridSize",
    )
    return cv2.createCLAHE(clipLimit=float(clip_limit), tileGridSize=tile_grid)


def apply_bgr_frame(bgr, mode=CANONICAL_MODE, *, clahe=None):
    """Apply deterministic native-320x240 CLAHE-only (no Median) to one uint8 BGR frame."""
    validate_mode(mode)
    require(
        isinstance(bgr, np.ndarray) and bgr.dtype == np.uint8 and bgr.shape == (*SOURCE_HW, 3),
        f"Expected native uint8 BGR frame shape {(*SOURCE_HW, 3)}, got {getattr(bgr, 'shape', None)} {getattr(bgr, 'dtype', None)}",
    )
    if mode == "bypass":
        return bgr.copy()
    enhancer = _make_clahe() if clahe is None else clahe
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    l_eq = enhancer.apply(l_ch)
    out = cv2.cvtColor(cv2.merge((l_eq, a_ch, b_ch)), cv2.COLOR_LAB2BGR)
    require(
        isinstance(out, np.ndarray) and out.dtype == np.uint8 and out.shape == (*SOURCE_HW, 3),
        "CLAHE-only frame violated native shape/dtype invariant",
    )
    return out


def apply_bgr_clip(bgr_clip, mode=CANONICAL_MODE):
    """Apply deterministic native-320x240 CLAHE-only frame-by-frame to a (T, 240, 320, 3) uint8 BGR clip."""
    validate_mode(mode)
    require(
        isinstance(bgr_clip, np.ndarray) and bgr_clip.dtype == np.uint8
        and bgr_clip.ndim == 4 and bgr_clip.shape[1:] == (*SOURCE_HW, 3)
        and bgr_clip.shape[0] >= 1,
        "Expected (T, 240, 320, 3) uint8 BGR clip",
    )
    clahe = _make_clahe() if mode == "clahe_only" else None
    return np.stack([apply_bgr_frame(bgr_clip[t], mode=mode, clahe=clahe) for t in range(bgr_clip.shape[0])])
