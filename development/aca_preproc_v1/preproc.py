"""Deterministic native-resolution (320x240) Section 3.1 preprocessing.

Implements the candidate Section 3.1 pipeline on native uint8 BGR frames
BEFORE any spatial resize or model input:
  native 320x240 BGR uint8
    -> cv2.medianBlur(ksize=3)
    -> BGR -> LAB (OpenCV uint8) -> CLAHE on L channel only (tileGridSize=(3,3), clipLimit=0.8)
    -> LAB -> BGR

All unspecified document details (ksize=3, per-channel OpenCV median, LAB L-channel,
OpenCV uint8 CLAHE clipLimit=0.8 scale) are explicitly recorded as project assumptions.
"""
import hashlib
import json

import cv2
import numpy as np

SOURCE_HW = (240, 320)
MEDIAN_KSIZE = 3
CLAHE_TILE_GRID = (3, 3)
CLAHE_CLIP_LIMIT = 0.8
MODES = ("bypass", "median_only", "clahe_only", "median_clahe")
VERSION = "preproc_3_1_native320x240_median3_lab_clahe3x3_0p8_v1"

POLICY = {
    "version": VERSION,
    "canonical_mode": "median_clahe",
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
        "op": "cv2.medianBlur",
        "ksize": MEDIAN_KSIZE,
        "channel_mode": "per_channel_BGR_uint8",
        "border_mode": "BORDER_REPLICATE_opencv_default",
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
        "ksize=3 not specified in excerpt; chosen as minimal symmetric odd kernel",
        "OpenCV cv2.medianBlur operates per BGR channel with BORDER_REPLICATE",
        "LAB L-channel chosen to avoid per-channel RGB color shifts; OpenCV uint8 LAB L differs from MATLAB float L",
        "OpenCV clipLimit=0.8 scales by tile_pixels/hist_bins with min clip floor and is not equivalent to MATLAB/skimage normalized [0,1] clipLimit=0.8",
        "Candidate implementation of advisor excerpt; NOT claimed to be exact original ACA author preprocessing",
    ],
}
POLICY_SHA = hashlib.sha256(
    json.dumps(POLICY, sort_keys=True, separators=(",", ":")).encode("utf-8")
).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def validate_mode(mode):
    require(isinstance(mode, str) and mode in MODES, f"Unsupported preprocessing mode: {mode!r}")


def _make_clahe(clip_limit=CLAHE_CLIP_LIMIT, tile_grid=CLAHE_TILE_GRID):
    require(isinstance(clip_limit, (int, float)) and not isinstance(clip_limit, bool) and clip_limit > 0.0,
            "CLAHE clipLimit must be strictly positive; use mode='bypass' for unenhanced input")
    require(isinstance(tile_grid, tuple) and len(tile_grid) == 2
            and all(isinstance(v, int) and v >= 1 for v in tile_grid),
            "Invalid CLAHE tileGridSize")
    return cv2.createCLAHE(clipLimit=float(clip_limit), tileGridSize=tile_grid)


def apply_bgr_frame(bgr, mode="median_clahe", *, clahe=None):
    """Apply deterministic Section 3.1 preprocessing to one native 320x240 uint8 BGR frame.

    Does not mutate the caller's input array.
    """
    validate_mode(mode)
    require(isinstance(bgr, np.ndarray) and bgr.dtype == np.uint8
            and bgr.shape == (*SOURCE_HW, 3),
            f"Expected native uint8 BGR frame shape {(*SOURCE_HW, 3)}, got {getattr(bgr, 'shape', None)} {getattr(bgr, 'dtype', None)}")
    if mode == "bypass":
        return bgr.copy()
    out = bgr
    if mode in ("median_only", "median_clahe"):
        out = cv2.medianBlur(out, MEDIAN_KSIZE)
    if mode in ("clahe_only", "median_clahe"):
        enhancer = _make_clahe() if clahe is None else clahe
        lab = cv2.cvtColor(out, cv2.COLOR_BGR2LAB)
        l_ch, a_ch, b_ch = cv2.split(lab)
        l_eq = enhancer.apply(l_ch)
        out = cv2.cvtColor(cv2.merge((l_eq, a_ch, b_ch)), cv2.COLOR_LAB2BGR)
    require(isinstance(out, np.ndarray) and out.dtype == np.uint8
            and out.shape == (*SOURCE_HW, 3),
            "Preprocessed frame violated native shape/dtype invariant")
    return out


def apply_bgr_clip(bgr_clip, mode="median_clahe"):
    """Apply deterministic Section 3.1 preprocessing frame-by-frame to a (T, 240, 320, 3) uint8 BGR clip."""
    validate_mode(mode)
    require(isinstance(bgr_clip, np.ndarray) and bgr_clip.dtype == np.uint8
            and bgr_clip.ndim == 4 and bgr_clip.shape[1:] == (*SOURCE_HW, 3)
            and bgr_clip.shape[0] >= 1,
            "Expected (T, 240, 320, 3) uint8 BGR clip")
    clahe = _make_clahe() if mode in ("clahe_only", "median_clahe") else None
    return np.stack([apply_bgr_frame(bgr_clip[t], mode=mode, clahe=clahe) for t in range(bgr_clip.shape[0])])
