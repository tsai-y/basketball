"""Conditional factorized dual-head p(t|x)p(m|t,x) for Swin3D-T 8-class (exact capacity match: 27,856,622 params)."""

from __future__ import annotations

import hashlib
from typing import Any
from unittest.mock import patch

import torch
from torch import nn
import torch.nn.functional as F
from torchvision.models.video import swin_transformer as tv_swin
from torchvision.ops import StochasticDepth

from development.swin3d_t_binary50_v1.model import (
    MODEL_VARIANT_NAME,
    OFFICIAL_KINETICS400_URL,
    SWIN3D_T_NUM_BLOCKS,
    DynamicPosShiftedWindowAttention3d,
    Swin3DTBinary50DynamicPos,
    build_swin3d_t_binary50_dynamic_pos,
)
from development.swin3d_t_eight_class_v1.model import (
    EXPECTED_LAYERNORM_COUNT,
    EXPECTED_STOCHASTIC_DEPTH_COUNT,
    EXPECTED_TOTAL_PARAMS,
    HEAD_SEED,
    NORM_POLICY,
    SEED,
    WEIGHT_SHA,
    WEIGHTS,
    need,
    sha,
)

VARIANT = "swin3d_t_dynamic_pos_eight_class_condhead_4x2"
NUM_SHOT_TYPES = 4  # 0=2p, 1=3p, 2=ft, 3=mp


class ConditionalFactorizedHead(nn.Module):
    """Factorized head computing exact joint 8-class log-probabilities log p(t|x) + log p(m|t,x).

    Class order matches frozen `CLASSES = ['2p0', '2p1', '3p0', '3p1', 'ft0', 'ft1', 'mp0', 'mp1']`:
      - even index `2*t`   -> Miss of shot type `t`
      - odd  index `2*t+1` -> Make of shot type `t`
    """

    def __init__(self, in_features: int = 768):
        super().__init__()
        self.in_features = in_features
        self.type_head = nn.Linear(in_features, NUM_SHOT_TYPES)
        self.make_head = nn.Linear(in_features, NUM_SHOT_TYPES)

    def forward_parts(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        z_type = self.type_head(x)  # [B, 4]
        z_make = self.make_head(x)  # [B, 4]
        log_pt = F.log_softmax(z_type, dim=-1)  # [B, 4]
        log_p_miss = F.logsigmoid(-z_make)  # [B, 4]
        log_p_make = F.logsigmoid(z_make)  # [B, 4]
        # Stack [B, 4, 2] -> reshape [B, 8]: [2p0, 2p1, 3p0, 3p1, ft0, ft1, mp0, mp1]
        joint_log_probs = torch.stack((log_pt + log_p_miss, log_pt + log_p_make), dim=-1).reshape(x.shape[0], 8)
        return z_type, z_make, joint_log_probs

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, _, joint_log_probs = self.forward_parts(x)
        return joint_log_probs


def decomposed_loss(z_type: torch.Tensor, z_make: torch.Tensor, targets8: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Explicit CE(type) + BCE(make | true_type) matching joint 8-class NLL sample-by-sample."""
    t_idx = torch.div(targets8, 2, rounding_mode="floor")
    m_tgt = (targets8 % 2).to(dtype=z_make.dtype)
    batch_idx = torch.arange(targets8.shape[0], device=targets8.device)
    type_ce = F.cross_entropy(z_type, t_idx, reduction="none")
    make_bce = F.binary_cross_entropy_with_logits(z_make[batch_idx, t_idx], m_tgt, reduction="none")
    return type_ce + make_bce, type_ce, make_bce


def validate_architecture(model: nn.Module) -> dict[str, Any]:
    need(isinstance(model, Swin3DTBinary50DynamicPos), "Expected Swin3DTBinary50DynamicPos backbone")
    bn_count = sum(
        1 for m in model.modules() if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d))
    )
    ln_count = sum(1 for m in model.modules() if isinstance(m, nn.LayerNorm))
    dyn_attn_count = sum(1 for m in model.modules() if isinstance(m, DynamicPosShiftedWindowAttention3d))
    sd_layers = [m for m in model.modules() if isinstance(m, StochasticDepth)]
    need(bn_count == 0, f"Expected 0 BatchNorm layers, found {bn_count}")
    need(ln_count == EXPECTED_LAYERNORM_COUNT, f"Expected {EXPECTED_LAYERNORM_COUNT} LayerNorm layers")
    need(dyn_attn_count == SWIN3D_T_NUM_BLOCKS, f"Expected {SWIN3D_T_NUM_BLOCKS} dynamic attn blocks")
    need(len(sd_layers) == EXPECTED_STOCHASTIC_DEPTH_COUNT, f"Expected {EXPECTED_STOCHASTIC_DEPTH_COUNT} StochasticDepth layers")
    need(
        isinstance(model.head, ConditionalFactorizedHead)
        and model.head.type_head.in_features == 768
        and model.head.type_head.out_features == 4
        and model.head.make_head.in_features == 768
        and model.head.make_head.out_features == 4,
        "Expected ConditionalFactorizedHead(768 -> 4 type + 4 conditional make)",
    )
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    need(
        total_params == EXPECTED_TOTAL_PARAMS and trainable_params == EXPECTED_TOTAL_PARAMS,
        f"Expected exact capacity match {EXPECTED_TOTAL_PARAMS}, got total={total_params}, trainable={trainable_params}",
    )
    return {
        "batchnorm_count": bn_count,
        "layernorm_count": ln_count,
        "dynamic_attn_blocks": dyn_attn_count,
        "stochastic_depth_count": len(sd_layers),
        "stochastic_depth_p_range": [float(sd_layers[0].p), float(sd_layers[-1].p)],
        "head_type": "ConditionalFactorizedHead(768 -> Linear(768,4) type + Linear(768,4) make|type)",
        "total_params": total_params,
        "trainable_params": trainable_params,
    }


def training_mode(model: nn.Module) -> None:
    model.train()
    validate_architecture(model)


def initialized(variant: str = VARIANT, seed: int = SEED) -> tuple[Swin3DTBinary50DynamicPos, dict[str, Any]]:
    """Build pretrained Swin3D-T + ConditionalFactorizedHead matching baseline post-init CPU+CUDA RNG."""
    need(variant == VARIANT, f"Only {VARIANT} is supported, got {variant!r}")
    need(int(seed) == SEED, f"Only seed {SEED} is supported here, got {seed!r}")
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
        model = build_swin3d_t_binary50_dynamic_pos(
            strict_contract_shape=True,
            pretrained_400_state_dict=raw_sd,
            head_seed=head_seed,
        )

    # Match the exact post-init CPU and CUDA RNG state of s24 3.1 single-head baseline
    # (`torch.manual_seed(head_seed)` sets CUDA RNG to head_seed with 0 CUDA draws; CPU RNG restored).
    cpu_state = torch.get_rng_state()
    try:
        torch.manual_seed(head_seed)
        new_head = ConditionalFactorizedHead(768)
        nn.init.zeros_(new_head.type_head.bias)
        nn.init.zeros_(new_head.make_head.bias)
        model.head = new_head
    finally:
        torch.set_rng_state(cpu_state)

    sd = model.state_dict()
    non_head_keys = [k for k in raw_sd.keys() if k not in ("head.weight", "head.bias")]
    need(len(non_head_keys) == 183, f"Expected 183 non-head keys, got {len(non_head_keys)}")
    for k in non_head_keys:
        need(torch.equal(sd[k], raw_sd[k]), f"Non-head tensor diverged from checkpoint: {k}")

    arch = validate_architecture(model)
    type_w_sha = hashlib.sha256(model.head.type_head.weight.detach().numpy().tobytes()).hexdigest()
    make_w_sha = hashlib.sha256(model.head.make_head.weight.detach().numpy().tobytes()).hexdigest()
    biases_zero = bool(
        torch.equal(model.head.type_head.bias.detach(), torch.zeros_like(model.head.type_head.bias))
        and torch.equal(model.head.make_head.bias.detach(), torch.zeros_like(model.head.make_head.bias))
    )
    need(biases_zero, "Expected zero-initialized conditional head biases")

    metadata = {
        "model_variant": f"{MODEL_VARIANT_NAME}_eight_class_condhead_4x2",
        "variant": variant,
        "train_seed": int(seed),
        "head_initialization_seed": head_seed,
        "type_head_weight_sha256": type_w_sha,
        "make_head_weight_sha256": make_w_sha,
        "head_biases_all_zero": biases_zero,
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
