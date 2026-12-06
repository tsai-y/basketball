"""Exp 5B model: Swin3D-T 8-class (224x224) with zero-init Spatial 2x2 Grid Residual Head.

Architecture contract:
  - Identical Kinetics-400 Swin3D-T backbone (183 non-head tensors bitwise verified) and
    identical 8-class global head Linear(768, 8) (head_seed=20264024, zero bias,
    head_weight_sha256 = 5f1446d5...) as the promoted s24 Exp 5A-2A champion.
  - On Stage 4 output `h` of shape `[B, 768, 25, 7, 7]` (after `norm` and `permute`):
      global_feat = avgpool(h).flatten(1)                             # [B, 768]
      logits_global = backbone.head(global_feat)                      # [B, 8]
      spatial_2x2 = adaptive_avg_pool2d(h.mean(dim=2), (2, 2)).flatten(1)  # [B, 3072]
      logits_spatial = spatial_head(spatial_norm(spatial_2x2))        # [B, 8]
      logits = logits_global + logits_spatial
    where `spatial_norm = LayerNorm(3072)` and `spatial_head = Linear(3072, 8, bias=False)`
    initialized strictly to 0.0.
  - Added parameters: 6,144 (LayerNorm) + 24,576 (Linear) = +30,720 (+0.11% -> 27,887,342 total).
  - Constructing `spatial_norm` and `spatial_head` is isolated inside `torch.random.fork_rng`
    over CPU + visible CUDA devices, preserving exact pre-step-1 CPU and CUDA RNG parity.
"""
from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torchvision.ops import StochasticDepth

from development.swin3d_t_binary50_v1.model import (
    SWIN3D_T_NUM_BLOCKS,
    DynamicPosShiftedWindowAttention3d,
)
from development.swin3d_t_eight_class_exp5a_224_v1 import model as base_224

VARIANT = "swin3d_t_dynamic_pos_eight_class_224x224_spatial_pool2x2_v1"
SEED = base_224.SEED
HEAD_SEED = base_224.HEAD_SEED  # 20264024
NUM_CLASSES = base_224.NUM_CLASSES  # 8
SPATIAL_GRID_HW = (2, 2)
SPATIAL_DIM = 768 * SPATIAL_GRID_HW[0] * SPATIAL_GRID_HW[1]  # 3072
NORM_POLICY = "swin3d_t_native_29_layernorm_0_batchnorm_12_stochastic_depth_0_to_0p1_plus_1_spatial_head_layernorm"

EXPECTED_SPATIAL_NORM_PARAMS = SPATIAL_DIM * 2  # 6144
EXPECTED_SPATIAL_HEAD_PARAMS = SPATIAL_DIM * NUM_CLASSES  # 24576
EXPECTED_ADDED_PARAMS = EXPECTED_SPATIAL_NORM_PARAMS + EXPECTED_SPATIAL_HEAD_PARAMS  # 30720
EXPECTED_TOTAL_PARAMS = base_224.EXPECTED_TOTAL_PARAMS + EXPECTED_ADDED_PARAMS  # 27887342
EXPECTED_LAYERNORM_COUNT = 30  # 29 backbone + 1 spatial_norm
EXPECTED_STOCHASTIC_DEPTH_COUNT = 12

need = base_224.need


class Swin3DTEightClass224SpatialPool2x2(nn.Module):
    """Wraps 224x224 Swin3D-T 8-class backbone with a zero-init 2x2 spatial grid residual head."""

    def __init__(self, backbone: base_224.Swin3DTEightClassDynamicPos224) -> None:
        super().__init__()
        self.backbone = backbone
        self.spatial_norm = nn.LayerNorm(SPATIAL_DIM)
        self.spatial_head = nn.Linear(SPATIAL_DIM, NUM_CLASSES, bias=False)
        nn.init.zeros_(self.spatial_head.weight)
        self.model_variant = VARIANT

    def forward_components(self, x: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        self.backbone.validate_input(x)
        h = self.backbone.patch_embed(x)
        h = self.backbone.pos_drop(h)
        h = self.backbone.features(h)
        h = self.backbone.norm(h)
        h = h.permute(0, 4, 1, 2, 3)  # [B, 768, 25, 7, 7]

        global_feat = torch.flatten(self.backbone.avgpool(h), 1)
        logits_global = self.backbone.head(global_feat)

        # Deterministic exact 2x2 spatial quadrant pooling on 7x7 grid (equivalent to adaptive_avg_pool2d((2,2)):
        # start = floor(i*7/2) in {0, 3}, end = ceil((i+1)*7/2) in {4, 7}; avoids non-deterministic CUDA kernel).
        h_spatial = h.mean(dim=2)  # [B, 768, 7, 7]
        need(
            tuple(h_spatial.shape[-2:]) == (7, 7),
            f"Expected Stage 4 spatial grid (7, 7), got {tuple(h_spatial.shape[-2:])}",
        )
        q_tl = h_spatial[:, :, 0:4, 0:4].mean(dim=(-2, -1))
        q_tr = h_spatial[:, :, 0:4, 3:7].mean(dim=(-2, -1))
        q_bl = h_spatial[:, :, 3:7, 0:4].mean(dim=(-2, -1))
        q_br = h_spatial[:, :, 3:7, 3:7].mean(dim=(-2, -1))
        spatial_2x2 = torch.cat((q_tl, q_tr, q_bl, q_br), dim=1)  # [B, 3072]
        logits_spatial = self.spatial_head(self.spatial_norm(spatial_2x2))
        logits = logits_global + logits_spatial
        return logits, logits_global, logits_spatial

    def forward(self, x: Tensor) -> Tensor:
        logits, _, _ = self.forward_components(x)
        return logits

    def collect_last_runtime_geometries(self) -> list[dict[str, Any]]:
        return self.backbone.collect_last_runtime_geometries()


def validate_architecture(model: nn.Module) -> dict[str, Any]:
    need(isinstance(model, Swin3DTEightClass224SpatialPool2x2), f"Expected Swin3DTEightClass224SpatialPool2x2, got {type(model).__name__}")
    need(isinstance(model.backbone, base_224.Swin3DTEightClassDynamicPos224), "Expected 224x224 backbone")
    need(model.backbone.strict_contract_shape is True, "strict_contract_shape must be True")

    bn_count = sum(
        1 for m in model.modules() if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d))
    )
    ln_count = sum(1 for m in model.modules() if isinstance(m, nn.LayerNorm))
    dyn_attn_count = sum(1 for m in model.modules() if isinstance(m, DynamicPosShiftedWindowAttention3d))
    sd_layers = [m for m in model.modules() if isinstance(m, StochasticDepth)]

    need(bn_count == 0, f"Expected 0 BatchNorm layers, found {bn_count}")
    need(ln_count == EXPECTED_LAYERNORM_COUNT, f"Expected {EXPECTED_LAYERNORM_COUNT} LayerNorm layers, found {ln_count}")
    need(dyn_attn_count == SWIN3D_T_NUM_BLOCKS, f"Expected {SWIN3D_T_NUM_BLOCKS} dynamic attn blocks, found {dyn_attn_count}")
    need(len(sd_layers) == EXPECTED_STOCHASTIC_DEPTH_COUNT, f"Expected {EXPECTED_STOCHASTIC_DEPTH_COUNT} StochasticDepth layers")
    need(
        isinstance(model.backbone.head, nn.Linear)
        and model.backbone.head.in_features == 768
        and model.backbone.head.out_features == NUM_CLASSES,
        "Expected global Linear(768, 8) head",
    )
    need(
        isinstance(model.spatial_head, nn.Linear)
        and model.spatial_head.in_features == SPATIAL_DIM
        and model.spatial_head.out_features == NUM_CLASSES
        and model.spatial_head.bias is None,
        "Expected spatial Linear(3072, 8, bias=False) head",
    )

    added_params = sum(p.numel() for p in model.spatial_norm.parameters()) + sum(
        p.numel() for p in model.spatial_head.parameters()
    )
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    need(added_params == EXPECTED_ADDED_PARAMS, f"Unexpected added params: {added_params} != {EXPECTED_ADDED_PARAMS}")
    need(
        total_params == EXPECTED_TOTAL_PARAMS and trainable_params == EXPECTED_TOTAL_PARAMS,
        f"Unexpected param counts: total={total_params}, trainable={trainable_params}",
    )
    return {
        "batchnorm_count": bn_count,
        "layernorm_count": ln_count,
        "dynamic_attn_blocks": dyn_attn_count,
        "stochastic_depth_count": len(sd_layers),
        "stochastic_depth_p_range": [float(sd_layers[0].p), float(sd_layers[-1].p)],
        "head_out_features": NUM_CLASSES,
        "spatial_grid_hw": list(SPATIAL_GRID_HW),
        "spatial_head_added_params": added_params,
        "total_params": total_params,
        "trainable_params": trainable_params,
    }


def training_mode(model: nn.Module) -> None:
    model.train()
    validate_architecture(model)


def initialized(variant: str = VARIANT, seed: int = SEED) -> tuple[Swin3DTEightClass224SpatialPool2x2, dict[str, Any]]:
    """Build pretrained 224x224 Swin3D-T 8-class + zero-init 2x2 spatial grid residual head."""
    need(variant == VARIANT, f"Only {VARIANT} is supported, got {variant!r}")
    need(int(seed) == SEED, f"Only seed {SEED} is supported, got {seed!r}")

    backbone, base_meta = base_224.initialized(base_224.VARIANT, SEED)

    cuda_devices = list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []
    with torch.random.fork_rng(devices=cuda_devices):
        model = Swin3DTEightClass224SpatialPool2x2(backbone=backbone)

    arch = validate_architecture(model)
    spatial_weight_zero = bool(
        torch.equal(model.spatial_head.weight.detach(), torch.zeros_like(model.spatial_head.weight))
    )
    need(spatial_weight_zero, "Expected exact zero-initialized spatial_head.weight")

    metadata = {
        **base_meta,
        "model_variant": VARIANT,
        "variant": variant,
        "normalization_policy": NORM_POLICY,
        "spatial_pool_head": {
            "grid_hw": list(SPATIAL_GRID_HW),
            "formula": "logits = backbone.head(avgpool3d(h)) + spatial_head(LayerNorm(adaptive_avg_pool2d(h.mean(T), (2,2)).flatten()))",
            "spatial_head_weight_all_zero": spatial_weight_zero,
            "added_params": EXPECTED_ADDED_PARAMS,
        },
        "architecture": arch,
    }
    return model, metadata
