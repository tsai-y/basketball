"""Seed20261025 224x224-guarded Swin3D-T 8-class initializer (head_seed=20264025)."""
from __future__ import annotations

import hashlib
from typing import Any
from unittest.mock import patch

import torch
from torch import nn
from torchvision.models.video import swin_transformer as tv_swin

from development.swin3d_t_binary50_spatial_224_v1.model import (
    CONTRACT_HEIGHT_224,
    CONTRACT_WIDTH_224,
)
from development.swin3d_t_binary50_v1.model import (
    CONTRACT_CHANNELS,
    CONTRACT_FRAMES,
    OFFICIAL_KINETICS400_URL,
    replace_head_for_binary,
)
from development.swin3d_t_eight_class_exp5a_224_v1.model import (
    EXPECTED_TOTAL_PARAMS,
    NORM_POLICY,
    NUM_CLASSES,
    VARIANT,
    WEIGHT_SHA,
    WEIGHTS,
    Swin3DTEightClassDynamicPos224,
    need,
    sha,
    training_mode,
    validate_architecture,
)

SEED = 20261025
HEAD_SEED = 20264025  # SEED + 3000
EXPECTED_HEAD_WEIGHT_SHA_S25 = "0ba53d7587e549a22066556ef9fa233e762b7b7b8f50fe4cc77368102f5a24ea"


def initialized(variant: str = VARIANT, seed: int = SEED) -> tuple[Swin3DTEightClassDynamicPos224, dict[str, Any]]:
    """Build fresh pretrained 224x224-guarded Swin3D-T 8-class model for seed=20261025."""
    need(variant == VARIANT, f"Only {VARIANT} is supported, got {variant!r}")
    need(int(seed) == SEED, f"Only seed {SEED} is supported, got {seed!r}")
    need(WEIGHTS.is_file() and not WEIGHTS.is_symlink(), f"Locked weight file missing: {WEIGHTS}")
    actual_sha = sha(WEIGHTS)
    need(actual_sha == WEIGHT_SHA, f"Locked weight SHA-256 mismatch: {actual_sha} != {WEIGHT_SHA}")

    head_seed = int(seed) + 3000
    need(head_seed == HEAD_SEED, f"Unexpected head_seed {head_seed}")

    with patch.object(
        tv_swin.Swin3D_T_Weights.KINETICS400_V1,
        "get_state_dict",
        side_effect=AssertionError("Network weight download forbidden during formal initialization"),
    ):
        raw_sd = torch.load(WEIGHTS, map_location="cpu", weights_only=True)
        model = Swin3DTEightClassDynamicPos224(num_classes=400, strict_contract_shape=True)
        incompatible = model.load_state_dict(raw_sd, strict=True)
        need(
            len(incompatible.missing_keys) == 0 and len(incompatible.unexpected_keys) == 0,
            f"Unexpected 400-class load mismatch: {incompatible}",
        )
        replace_head_for_binary(model, num_classes=2, head_seed=head_seed)

    # Mirror exact 8-class head swap sequence of pair25_v1.model.initialized for CPU+CUDA RNG parity.
    cpu_state = torch.get_rng_state()
    try:
        torch.manual_seed(head_seed)
        new_head = nn.Linear(768, NUM_CLASSES)
        nn.init.zeros_(new_head.bias)
        model.head = new_head
    finally:
        torch.set_rng_state(cpu_state)

    sd = model.state_dict()
    non_head_keys = [k for k in raw_sd.keys() if k not in ("head.weight", "head.bias")]
    need(len(non_head_keys) == 183, f"Expected 183 non-head keys, got {len(non_head_keys)}")
    for k in non_head_keys:
        need(torch.equal(sd[k], raw_sd[k]), f"Non-head tensor diverged from checkpoint: {k}")

    arch = validate_architecture(model)
    head_weight_sha = hashlib.sha256(model.head.weight.detach().numpy().tobytes()).hexdigest()
    need(
        head_weight_sha == EXPECTED_HEAD_WEIGHT_SHA_S25,
        f"Head weight SHA mismatch vs s25 3.1 baseline: {head_weight_sha} != {EXPECTED_HEAD_WEIGHT_SHA_S25}",
    )
    head_bias_zero = bool(torch.equal(model.head.bias.detach(), torch.zeros_like(model.head.bias)))
    need(head_bias_zero, "Expected zero-initialized 8-class head bias")

    metadata = {
        "model_variant": VARIANT,
        "variant": variant,
        "input_shape_guard": [CONTRACT_CHANNELS, CONTRACT_FRAMES, CONTRACT_HEIGHT_224, CONTRACT_WIDTH_224],
        "train_seed": int(seed),
        "head_initialization_seed": head_seed,
        "head_weight_sha256": head_weight_sha,
        "head_bias_all_zero": head_bias_zero,
        "pretrained_weights": {
            "enum": "torchvision.models.video.Swin3D_T_Weights.KINETICS400_V1",
            "official_url": OFFICIAL_KINETICS400_URL,
            "local_path": str(WEIGHTS),
            "full_sha256": actual_sha,
            "strict_400class_loaded_before_head_swap": True,
            "non_head_tensors_bitwise_verified": len(non_head_keys),
            "trained_weights_from_engineering_used": False,
        },
        "normalization_policy": NORM_POLICY,
        "architecture": arch,
    }
    return model, metadata
