"""Exp 7A model: R(2+1)D-18 8-class with strict [B, 3, 50, 240, 320] guard & frozen BN3d stats.

Cross-architecture system comparison against promoted Exp 5C (Swin3D-T native 240x320):
  - Backbone: torchvision.models.video.r2plus1d_18 (Tran et al., CVPR 2018), loaded strictly
    from locked local R2Plus1D_18_Weights.KINETICS400_V1 checkpoint (400-class strict=True,
    222 non-fc tensors verified bitwise).
  - Head: Linear(512, 8) initialized with isolated head_seed=20264024, zero bias.
  - BN3d policy (explicitly locked for microbatch=1): all 37 BatchNorm3d layers keep frozen
    running_mean / running_var / num_batches_tracked (module.eval() enforced after every
    model.train()), while affine weight & bias remain trainable (requires_grad=True).
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any
from unittest.mock import patch

import torch
from torch import Tensor, nn
from torchvision.models.video import R2Plus1D_18_Weights, r2plus1d_18

from development.aca_reconstruction_v2 import formal_train as original

ROOT = Path(__file__).resolve().parents[2]
WEIGHTS = ROOT / "development/r2plus1d_18_eight_class_exp7a_v1/artifacts/r2plus1d_18-91a641e6.pth"
OFFICIAL_KINETICS400_URL = "https://download.pytorch.org/models/r2plus1d_18-91a641e6.pth"
WEIGHT_SIZE_BYTES = 126162996
WEIGHT_SHA = "91a641e6c2ab531d1aca5f4321b4d802ec5c3babc15df855cdb6e39c6a1107c8"

CONTRACT_CHANNELS = 3
CONTRACT_FRAMES = 50
CONTRACT_HEIGHT_240 = 240
CONTRACT_WIDTH_320 = 320

VARIANT = "r2plus1d_18_eight_class_native240x320_frozen_bn_v1"
SEED = 20261024
HEAD_SEED = 20264024
NUM_CLASSES = 8
EXPECTED_TOTAL_PARAMS = 31304229
EXPECTED_BN3D_COUNT = 37
NORM_POLICY = {
    "policy": "freeze_all_37_bn3d_running_stats_keep_affine_weight_bias_trainable",
    "reason": "microbatch_1_with_grad_accum_16_does_not_provide_batch_stats_per_bn_forward",
    "bn3d_count": EXPECTED_BN3D_COUNT,
    "running_stats_frozen": True,
    "affine_params_trainable": True,
    "enforced_after_every_model_train": True,
}

need = original.need
sha = original.sha


class R2Plus1D18EightClassNative240x320(nn.Module):
    """R(2+1)D-18 8-class wrapper enforcing strict [B, 3, 50, 240, 320] FP32 input contract."""

    def __init__(self, *, strict_contract_shape: bool = True) -> None:
        super().__init__()
        self.strict_contract_shape = bool(strict_contract_shape)
        self.backbone = r2plus1d_18(weights=None)

    def validate_input(self, x: Tensor) -> None:
        if not isinstance(x, Tensor):
            raise TypeError(f"Expected torch.Tensor input, got {type(x).__name__}")
        if x.ndim != 5:
            raise ValueError(f"Expected 5D [B, C, T, H, W] input, got shape {tuple(x.shape)}")
        if x.dtype != torch.float32:
            raise ValueError(f"Expected float32 input, got dtype {x.dtype}")
        b, c, t, h, w = x.shape
        if b < 1 or c != CONTRACT_CHANNELS:
            raise ValueError(f"Expected B>=1 and C={CONTRACT_CHANNELS}, got shape {tuple(x.shape)}")
        if self.strict_contract_shape:
            expected_cthw = (CONTRACT_CHANNELS, CONTRACT_FRAMES, CONTRACT_HEIGHT_240, CONTRACT_WIDTH_320)
            if (c, t, h, w) != expected_cthw:
                raise ValueError(
                    f"Strict native 240x320 contract requires [B, 3, 50, 240, 320], got {tuple(x.shape)}"
                )
        if not torch.isfinite(x).all():
            raise ValueError("Input tensor contains NaN or Inf values")

    def forward(self, x: Tensor) -> Tensor:
        self.validate_input(x)
        return self.backbone(x)


def bn3d_modules(model: nn.Module) -> list[nn.BatchNorm3d]:
    return [m for m in model.modules() if isinstance(m, nn.BatchNorm3d)]


def freeze_bn3d_running_stats(model: nn.Module) -> None:
    for m in bn3d_modules(model):
        m.eval()
        need(
            m.weight is not None and m.weight.requires_grad and m.bias is not None and m.bias.requires_grad,
            "BN3d affine weight/bias must remain trainable",
        )


def validate_architecture(model: nn.Module, *, require_bn_eval: bool = False) -> dict[str, Any]:
    need(isinstance(model, R2Plus1D18EightClassNative240x320), "Expected R2Plus1D18EightClassNative240x320")
    need(model.strict_contract_shape is True, "strict_contract_shape must be True")
    need(
        isinstance(model.backbone.fc, nn.Linear)
        and model.backbone.fc.in_features == 512
        and model.backbone.fc.out_features == NUM_CLASSES,
        "Expected Linear(512, 8) fc head",
    )
    bns = bn3d_modules(model)
    need(len(bns) == EXPECTED_BN3D_COUNT, f"Expected {EXPECTED_BN3D_COUNT} BN3d layers, got {len(bns)}")
    if require_bn_eval:
        need(all(not m.training for m in bns), "All 37 BN3d layers must be in eval() mode during training")
    need(
        all(m.weight.requires_grad and m.bias.requires_grad for m in bns),
        "All 37 BN3d affine parameters must remain trainable",
    )
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    need(total_params == EXPECTED_TOTAL_PARAMS, f"Expected {EXPECTED_TOTAL_PARAMS} params, got {total_params}")
    need(trainable_params == EXPECTED_TOTAL_PARAMS, f"Expected all params trainable, got {trainable_params}")
    return {
        "total_params": total_params,
        "trainable_params": trainable_params,
        "bn3d_count": len(bns),
        "bn3d_all_eval": all(not m.training for m in bns),
        "bn3d_all_affine_trainable": True,
        "head_in_features": model.backbone.fc.in_features,
        "head_out_features": model.backbone.fc.out_features,
    }


def training_mode(model: nn.Module) -> None:
    model.train()
    freeze_bn3d_running_stats(model)
    validate_architecture(model, require_bn_eval=True)


def initialized(
    variant: str = VARIANT, seed: int = SEED
) -> tuple[R2Plus1D18EightClassNative240x320, dict[str, Any]]:
    """Build fresh pretrained R(2+1)D-18 8-class model from locked local K400 weights."""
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

    # Swap 400-class fc -> Linear(512, 8) with isolated head_seed=20264024 and zero bias.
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
    head_bias_zero = bool(torch.equal(model.backbone.fc.bias.detach(), torch.zeros_like(model.backbone.fc.bias)))
    need(head_bias_zero, "Expected zero-initialized 8-class fc bias")

    metadata = {
        "model_variant": VARIANT,
        "variant": variant,
        "input_shape_guard": [CONTRACT_CHANNELS, CONTRACT_FRAMES, CONTRACT_HEIGHT_240, CONTRACT_WIDTH_320],
        "train_seed": int(seed),
        "head_initialization_seed": head_seed,
        "head_weight_sha256": head_weight_sha,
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
