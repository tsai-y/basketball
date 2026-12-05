"""Exp 5A model: Swin3D-T 8-class single-head with strict [B, 3, 50, 224, 224] input guard.

Preserves:
  - Identical 183 Kinetics-400 pretrained backbone tensors (bitwise verified).
  - Identical 8-class Linear(768, 8) head (head_seed=20264024, zero bias, exact head_weight_sha256).
  - Identical pre-step-1 global CPU and CUDA RNG states as `swin3d_t_eight_class_v1.model.initialized`.
  - At 224x224, all 12 DynamicPosShiftedWindowAttention3d blocks operate at full native (8, 7, 7)
    windows with zero window clipping (Stage 4 spatial grid = 7x7 vs 4x5 at 120x160).
"""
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
    Swin3DTBinary50DynamicPos224,
)
from development.swin3d_t_binary50_v1.model import (
    CONTRACT_CHANNELS,
    CONTRACT_FRAMES,
    OFFICIAL_KINETICS400_URL,
    replace_head_for_binary,
)
from development.swin3d_t_eight_class_v1 import model as base_swin

VARIANT = "swin3d_t_dynamic_pos_eight_class_224x224_v1"
SEED = base_swin.SEED
HEAD_SEED = base_swin.HEAD_SEED  # 20264024
NUM_CLASSES = base_swin.NUM_CLASSES  # 8
WEIGHTS = base_swin.WEIGHTS
WEIGHT_SHA = base_swin.WEIGHT_SHA
NORM_POLICY = base_swin.NORM_POLICY
EXPECTED_TOTAL_PARAMS = base_swin.EXPECTED_TOTAL_PARAMS  # 27856622
EXPECTED_HEAD_WEIGHT_SHA = "5f1446d59e64cfd7ddd31062cefd27c14ec09c0cf2f3de9eb2d333091c1494f5"

need = base_swin.need
sha = base_swin.sha


class Swin3DTEightClassDynamicPos224(Swin3DTBinary50DynamicPos224):
    """Dynamic-pos Swin3D-T 8-class model with strict [B, 3, 50, 224, 224] input contract."""


def validate_architecture(model: nn.Module) -> dict[str, Any]:
    need(isinstance(model, Swin3DTEightClassDynamicPos224), "Expected Swin3DTEightClassDynamicPos224")
    need(model.strict_contract_shape is True, "strict_contract_shape must be True")
    return base_swin.validate_architecture(model)


def training_mode(model: nn.Module) -> None:
    model.train()
    validate_architecture(model)


def initialized(variant: str = VARIANT, seed: int = SEED) -> tuple[Swin3DTEightClassDynamicPos224, dict[str, Any]]:
    """Build fresh pretrained 224x224-guarded Swin3D-T 8-class model matching s24 baseline RNG & weights."""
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

    # Mirror exact 8-class head swap sequence of base_swin.initialized so CPU+CUDA RNG match bit-for-bit.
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
        head_weight_sha == EXPECTED_HEAD_WEIGHT_SHA,
        f"Head weight SHA mismatch vs s24 3.1 baseline: {head_weight_sha} != {EXPECTED_HEAD_WEIGHT_SHA}",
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
