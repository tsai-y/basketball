"""Seed20261025 R(2+1)D-18 8-class initializer (head_seed=20264025, native 240x320, frozen BN3d)."""
from __future__ import annotations

import hashlib
from typing import Any
from unittest.mock import patch

import torch
from torch import nn
from torchvision.models.video import R2Plus1D_18_Weights

from development.r2plus1d_18_eight_class_exp7a_v1.model import (
    CONTRACT_CHANNELS,
    CONTRACT_FRAMES,
    CONTRACT_HEIGHT_240,
    CONTRACT_WIDTH_320,
    EXPECTED_BN3D_COUNT,
    EXPECTED_TOTAL_PARAMS,
    NORM_POLICY,
    NUM_CLASSES,
    OFFICIAL_KINETICS400_URL,
    VARIANT,
    WEIGHT_SHA,
    WEIGHT_SIZE_BYTES,
    WEIGHTS,
    R2Plus1D18EightClassNative240x320,
    bn3d_modules,
    freeze_bn3d_running_stats,
    need,
    sha,
    training_mode,
    validate_architecture,
)

SEED = 20261025
HEAD_SEED = 20264025  # SEED + 3000
S24_HEAD_WEIGHT_SHA = "7a36a2f11645d42871348e66ca94a6ef0e03a9095d0c5b6432a72c692dadf065"


def initialized(
    variant: str = VARIANT, seed: int = SEED
) -> tuple[R2Plus1D18EightClassNative240x320, dict[str, Any]]:
    """Build fresh pretrained R(2+1)D-18 8-class model for seed=20261025 from locked K400 weights."""
    need(variant == VARIANT, f"Only {VARIANT} is supported, got {variant!r}")
    need(int(seed) == SEED, f"Only seed {SEED} is supported, got {seed!r}")
    need(WEIGHTS.is_file() and not WEIGHTS.is_symlink(), f"Locked weight file missing: {WEIGHTS}")
    actual_size = WEIGHTS.stat().st_size
    need(actual_size == WEIGHT_SIZE_BYTES, f"Locked weight size mismatch: {actual_size} != {WEIGHT_SIZE_BYTES}")
    actual_sha = sha(WEIGHTS)
    need(actual_sha == WEIGHT_SHA, f"Locked weight SHA-256 mismatch: {actual_sha} != {WEIGHT_SHA}")

    head_seed = int(seed) + 3000
    need(head_seed == HEAD_SEED, f"Unexpected head_seed {head_seed}")

    with patch.object(
        R2Plus1D_18_Weights.KINETICS400_V1,
        "get_state_dict",
        side_effect=AssertionError("Network weight download forbidden during formal initialization"),
    ):
        raw_sd = torch.load(WEIGHTS, map_location="cpu", weights_only=True)
        model = R2Plus1D18EightClassNative240x320(strict_contract_shape=True)
        incompatible = model.backbone.load_state_dict(raw_sd, strict=True)
        need(
            len(incompatible.missing_keys) == 0 and len(incompatible.unexpected_keys) == 0,
            f"Unexpected 400-class load mismatch: {incompatible}",
        )

    # Swap 400-class fc -> Linear(512, 8) with isolated head_seed=20264025 and zero bias.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(head_seed)
        new_fc = nn.Linear(512, NUM_CLASSES)
        nn.init.zeros_(new_fc.bias)
        model.backbone.fc = new_fc

    sd = model.backbone.state_dict()
    non_head_keys = [k for k in raw_sd.keys() if k not in ("fc.weight", "fc.bias")]
    need(len(non_head_keys) == 222, f"Expected 222 non-head keys, got {len(non_head_keys)}")
    for k in non_head_keys:
        need(torch.equal(sd[k], raw_sd[k]), f"Non-head tensor diverged from checkpoint: {k}")

    freeze_bn3d_running_stats(model)
    arch = validate_architecture(model, require_bn_eval=True)
    head_weight_sha = hashlib.sha256(model.backbone.fc.weight.detach().numpy().tobytes()).hexdigest()
    need(head_weight_sha != S24_HEAD_WEIGHT_SHA, "s25 head weight must differ from s24 head weight")
    head_bias_zero = bool(torch.equal(model.backbone.fc.bias.detach(), torch.zeros_like(model.backbone.fc.bias)))
    need(head_bias_zero, "Expected zero-initialized 8-class fc bias")

    metadata = {
        "model_variant": VARIANT,
        "variant": variant,
        "input_shape_guard": [CONTRACT_CHANNELS, CONTRACT_FRAMES, CONTRACT_HEIGHT_240, CONTRACT_WIDTH_320],
        "train_seed": int(seed),
        "head_initialization_seed": head_seed,
        "head_weight_sha256": head_weight_sha,
        "head_weight_differs_from_s24": head_weight_sha != S24_HEAD_WEIGHT_SHA,
        "head_bias_all_zero": head_bias_zero,
        "pretrained_weights": {
            "enum": "torchvision.models.video.R2Plus1D_18_Weights.KINETICS400_V1",
            "official_url": OFFICIAL_KINETICS400_URL,
            "local_path": str(WEIGHTS),
            "size_bytes": actual_size,
            "sha256": actual_sha,
            "strict_400class_loaded_before_head_swap": True,
            "non_head_tensors_bitwise_verified": len(non_head_keys),
        },
        "normalization_policy": NORM_POLICY,
        "architecture": arch,
    }
    return model, metadata
