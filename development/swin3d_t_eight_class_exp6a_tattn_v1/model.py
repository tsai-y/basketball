"""Exp 6A model: Zero-Init Gated Temporal Attention Pooling on promoted Exp 5C (native 240x320).

Single-factor change vs promoted Exp 5C s24 champion (`Swin3DTEightClassDynamicPosNative240x320`):
  - Replaces uniform 25-step temporal average before Linear(768, 8) with Ilse et al. (2018)
    GatedTemporalAttentionPool (embed_dim=768, hidden_dim=128, attn_seed=20265024, Option A init:
    V, U ~ trunc_normal_(0, 0.02, [-0.04, 0.04]), bias=0; w.weight = 0).
  - At step 0, alpha == uniform 1/25 across all 25 temporal tokens -> exact functional equivalence
    to Exp 5C uniform pooling (< 1e-6 FP32 reduction tolerance), with bounded convex weighting
    (softmax sum == 1) that prevents feature-norm explosion.
  - Preserves all 183 Kinetics-400 backbone tensors, identical Linear(768, 8) head
    (head_seed=20264024, head_weight_sha256=5f1446d5...), and identical pre-step-1 CPU/CUDA RNG.
  - Adds +196,992 params (+0.71%; total 28,053,614 params vs 27,856,622).
"""
from __future__ import annotations

import hashlib
from typing import Any
from unittest.mock import patch

import torch
from torch import Tensor, nn
from torchvision.models.video import swin_transformer as tv_swin
from torchvision.ops import StochasticDepth

from development.swin3d_t_binary50_formal_v1.model import (
    EXPECTED_LAYERNORM_COUNT,
    EXPECTED_STOCHASTIC_DEPTH_COUNT,
)
from development.swin3d_t_binary50_spatial_tattn_v1.model import (
    ATTN_HIDDEN_DIM,
    ATTN_PARAM_KEYS,
    ATTN_SEED,
    EXPECTED_NEW_ATTN_PARAMS,
    GatedTemporalAttentionPool,
)
from development.swin3d_t_binary50_v1.model import (
    CONTRACT_CHANNELS,
    CONTRACT_FRAMES,
    DynamicPosShiftedWindowAttention3d,
    OFFICIAL_KINETICS400_URL,
    SWIN3D_T_NUM_BLOCKS,
    replace_head_for_binary,
)
from development.swin3d_t_eight_class_exp5c_native240x320_v1.model import (
    CONTRACT_HEIGHT_240,
    CONTRACT_WIDTH_320,
    EXPECTED_HEAD_WEIGHT_SHA,
    EXPECTED_TOTAL_PARAMS as BASE_TOTAL_PARAMS,
    HEAD_SEED,
    NORM_POLICY,
    NUM_CLASSES,
    SEED,
    WEIGHT_SHA,
    WEIGHTS,
    Swin3DTEightClassDynamicPosNative240x320,
    need,
    sha,
)

VARIANT = "swin3d_t_dynamic_pos_eight_class_native240x320_tattn_v1"
EXPECTED_TOTAL_PARAMS = BASE_TOTAL_PARAMS + EXPECTED_NEW_ATTN_PARAMS  # 28,053,614


class Swin3DTEightClassDynamicPosNative240x320TAttn(Swin3DTEightClassDynamicPosNative240x320):
    """Native 240x320 Swin3D-T 8-class model with zero-init Gated Temporal Attention Pooling."""

    def __init__(
        self,
        *,
        num_classes: int = 400,
        strict_contract_shape: bool = True,
        head_seed: int | None = None,
        attn_seed: int = ATTN_SEED,
    ) -> None:
        super().__init__(
            num_classes=num_classes,
            strict_contract_shape=strict_contract_shape,
            head_seed=head_seed,
        )
        self.temporal_attn = GatedTemporalAttentionPool(
            embed_dim=self.num_features,
            hidden_dim=ATTN_HIDDEN_DIM,
            attn_seed=attn_seed,
        )

    def _forward_features_and_pool(self, x: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        self.validate_input(x)
        x = self.patch_embed(x)  # B, 25, 60, 80, 96
        x = self.pos_drop(x)
        x = self.features(x)     # B, 25, 8, 10, 768
        x = self.norm(x)
        h = x.mean(dim=(2, 3))   # B, 25, 768 (unchanged spatial mean)
        pooled, alpha = self.temporal_attn(h)
        logits = self.head(pooled)
        return logits, pooled, alpha

    def forward(self, x: Tensor) -> Tensor:
        logits, _, _ = self._forward_features_and_pool(x)
        return logits

    def forward_with_attention(self, x: Tensor) -> tuple[Tensor, Tensor]:
        logits, _, alpha = self._forward_features_and_pool(x)
        return logits, alpha.detach()


def validate_architecture(model: nn.Module) -> dict[str, Any]:
    need(
        isinstance(model, Swin3DTEightClassDynamicPosNative240x320TAttn),
        "Expected Swin3DTEightClassDynamicPosNative240x320TAttn",
    )
    need(model.strict_contract_shape is True, "strict_contract_shape must be True")
    need(
        isinstance(model.head, nn.Linear)
        and model.head.in_features == 768
        and model.head.out_features == NUM_CLASSES,
        "Expected Linear(768, 8) classification head",
    )
    need(
        isinstance(model.temporal_attn, GatedTemporalAttentionPool)
        and model.temporal_attn.embed_dim == 768
        and model.temporal_attn.hidden_dim == ATTN_HIDDEN_DIM,
        "Expected GatedTemporalAttentionPool(768, 128)",
    )
    dyn_count = sum(1 for m in model.modules() if isinstance(m, DynamicPosShiftedWindowAttention3d))
    ln_count = sum(1 for m in model.modules() if isinstance(m, nn.LayerNorm))
    sd_count = sum(1 for m in model.modules() if isinstance(m, StochasticDepth))
    bn_count = sum(1 for m in model.modules() if isinstance(m, nn.modules.batchnorm._BatchNorm))
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    need(dyn_count == SWIN3D_T_NUM_BLOCKS, f"Expected {SWIN3D_T_NUM_BLOCKS} dynamic blocks, got {dyn_count}")
    need(ln_count == EXPECTED_LAYERNORM_COUNT, f"Expected {EXPECTED_LAYERNORM_COUNT} LayerNorms, got {ln_count}")
    need(sd_count == EXPECTED_STOCHASTIC_DEPTH_COUNT, f"Expected {EXPECTED_STOCHASTIC_DEPTH_COUNT} SD, got {sd_count}")
    need(bn_count == 0, f"Expected 0 BatchNorm modules, got {bn_count}")
    need(total_params == EXPECTED_TOTAL_PARAMS, f"Expected {EXPECTED_TOTAL_PARAMS} params, got {total_params}")
    need(trainable_params == EXPECTED_TOTAL_PARAMS, f"Expected all params trainable, got {trainable_params}")
    return {
        "total_params": total_params,
        "trainable_params": trainable_params,
        "added_temporal_attn_params": EXPECTED_NEW_ATTN_PARAMS,
        "dynamic_attention_blocks": dyn_count,
        "layernorm_count": ln_count,
        "stochastic_depth_count": sd_count,
        "batchnorm_count": bn_count,
        "head_in_features": model.head.in_features,
        "head_out_features": model.head.out_features,
        "temporal_attn_hidden_dim": model.temporal_attn.hidden_dim,
    }


def training_mode(model: nn.Module) -> None:
    model.train()
    validate_architecture(model)


def initialized(
    variant: str = VARIANT, seed: int = SEED
) -> tuple[Swin3DTEightClassDynamicPosNative240x320TAttn, dict[str, Any]]:
    """Build fresh pretrained 240x320 Swin3D-T 8-class + zero-init Gated Temporal Attention model."""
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
        model = Swin3DTEightClassDynamicPosNative240x320TAttn(
            num_classes=400, strict_contract_shape=True, attn_seed=ATTN_SEED
        )
        incompatible = model.load_state_dict(raw_sd, strict=False)
        need(
            set(incompatible.missing_keys) == set(ATTN_PARAM_KEYS)
            and len(incompatible.unexpected_keys) == 0,
            f"Unexpected 400-class load mismatch: {incompatible}",
        )
        replace_head_for_binary(model, num_classes=2, head_seed=head_seed)

    # Mirror exact 8-class head swap sequence of Exp 5C so CPU+CUDA RNG match bit-for-bit.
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
        f"Head weight SHA mismatch vs Exp 5C s24 champion: {head_weight_sha} != {EXPECTED_HEAD_WEIGHT_SHA}",
    )
    head_bias_zero = bool(torch.equal(model.head.bias.detach(), torch.zeros_like(model.head.bias)))
    w_all_zero = bool(torch.equal(model.temporal_attn.w.weight.detach(), torch.zeros_like(model.temporal_attn.w.weight)))
    need(head_bias_zero and w_all_zero, "Expected zero head bias and zero temporal_attn.w.weight")

    attn_sha = hashlib.sha256(
        b"".join(sd[k].detach().numpy().tobytes() for k in ATTN_PARAM_KEYS)
    ).hexdigest()

    metadata = {
        "model_variant": VARIANT,
        "variant": variant,
        "input_shape_guard": [CONTRACT_CHANNELS, CONTRACT_FRAMES, CONTRACT_HEIGHT_240, CONTRACT_WIDTH_320],
        "train_seed": int(seed),
        "head_initialization_seed": head_seed,
        "head_weight_sha256": head_weight_sha,
        "head_bias_all_zero": head_bias_zero,
        "temporal_attn_seed": ATTN_SEED,
        "temporal_attn_w_all_zero": w_all_zero,
        "temporal_attn_state_sha256": attn_sha,
        "pretrained_weights": {
            "source_url": OFFICIAL_KINETICS400_URL,
            "local_path": str(WEIGHTS),
            "sha256": actual_sha,
        },
        "architecture": arch,
    }
    return model, metadata
