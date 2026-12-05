"""Exp 4 model: Swin3D-T 8-class single-head with Stage 4 zero-init residual LSTA + TSCI.

Architecture contract:
  - Identical Kinetics-400 Swin3D-T backbone (183 non-head tensors bitwise verified) and
    identical 8-class single-head Linear(768, 8) (head_seed=20264024, zero bias) as the
    promoted s24 Section 3.1 champion (`swin3d_t_eight_class_v1`).
  - Inserts `Stage4ZeroInitACA` right after `norm` + `permute(0, 4, 1, 2, 3)` on Stage 4
    feature tensor `x` of shape `[B, 768, 25, 4, 5]`, immediately before `avgpool` and `head`:
        y = x + gamma_lsta * lsta(x) + gamma_tsci * tsci(x)
    where `gamma_lsta`, `gamma_tsci` are per-channel learnable parameters of shape
    `[1, 768, 1, 1, 1]` initialized strictly to 0.0.
  - `Stage4SeparableLSTA(channels=768, frames=25)` follows `aca_reconstruction_v2.SeparableLSTA`
    with `ReconstructionConfig(frames=25, reduction=16, short_kernel=3, dynamic_kernel=3,
    temporal_hidden_ratio=0.25, gate_sigmoid=True, gate_groups="dense")` (matching Swin3D-T's
    temporal length T'=25 after patch_embed stride 2).
  - `TSCI` is reused verbatim from `development.aca_net_v1.modules.TSCI` (3 orthogonal 7x7
    SpatialGate branches, each with trainable `BatchNorm2d(1)`).
  - Initializing `Stage4ZeroInitACA` happens inside `torch.random.fork_rng` covering BOTH CPU
    and CUDA devices, so pre-step-1 global CPU and CUDA RNG states match the champion baseline
    bit-for-bit.
"""

from __future__ import annotations

import hashlib
from typing import Any

import torch
from torch import Tensor, nn
from torchvision.ops import StochasticDepth

from development.aca_net_v1.modules import LSTA, TSCI, ReconstructionConfig
from development.swin3d_t_binary50_v1.model import (
    SWIN3D_T_NUM_BLOCKS,
    DynamicPosShiftedWindowAttention3d,
    Swin3DTBinary50DynamicPos,
)
from development.swin3d_t_eight_class_v1 import model as base_swin

VARIANT = "swin3d_t_dynamic_pos_eight_class_stage4_aca_v1"
SEED = base_swin.SEED
LSTA_SEED = SEED + 1000  # 20262024
TSCI_SEED = SEED + 2000  # 20263024
HEAD_SEED = base_swin.HEAD_SEED  # 20264024
NUM_CLASSES = base_swin.NUM_CLASSES  # 8
STAGE4_CHANNELS = 768
STAGE4_FRAMES = 25
STAGE4_HEIGHT = 4
STAGE4_WIDTH = 5

NORM_POLICY = (
    "swin3d_t_native_29_layernorm_12_stochastic_depth_0_to_0p1_"
    "plus_stage4_lsta_3_instancenorm3d_affine_false_"
    "plus_stage4_tsci_3_trainable_batchnorm2d"
)

EXPECTED_LSTA_PARAMS = 853473  # 589824 + 20736 + 20736 + (110640+111360) + (156+21)
EXPECTED_TSCI_PARAMS = 300     # 3 * (2*1*7*7 + 2)
EXPECTED_GAMMA_PARAMS = 1536   # 768 + 768
EXPECTED_STAGE4_ACA_PARAMS = EXPECTED_LSTA_PARAMS + EXPECTED_TSCI_PARAMS + EXPECTED_GAMMA_PARAMS  # 855309
EXPECTED_TOTAL_PARAMS = base_swin.EXPECTED_TOTAL_PARAMS + EXPECTED_STAGE4_ACA_PARAMS  # 28711931
EXPECTED_LAYERNORM_COUNT = base_swin.EXPECTED_LAYERNORM_COUNT  # 29
EXPECTED_BATCHNORM_COUNT = 3   # TSCI channel/height/width SpatialGate BatchNorm2d(1)
EXPECTED_INSTANCENORM_COUNT = 3  # LSTA gate_value/gate_control/gate_output InstanceNorm3d
EXPECTED_STOCHASTIC_DEPTH_COUNT = base_swin.EXPECTED_STOCHASTIC_DEPTH_COUNT  # 12

need = base_swin.need


class Stage4SeparableLSTA(LSTA):
    """SeparableLSTA adapted to Swin3D-T Stage 4 temporal length T'=25 and C=768."""

    def __init__(self, channels: int = STAGE4_CHANNELS, frames: int = STAGE4_FRAMES) -> None:
        nn.Module.__init__(self)
        self.config = ReconstructionConfig(
            frames=frames,
            reduction=16,
            short_kernel=3,
            dynamic_kernel=3,
            temporal_hidden_ratio=0.25,
            gate_sigmoid=True,
            gate_groups="dense",
        )

        def block(k: int, groups: int) -> nn.Sequential:
            return nn.Sequential(
                nn.Conv3d(channels, channels, k, padding=k // 2, groups=groups, bias=False),
                nn.InstanceNorm3d(channels, eps=1e-5, affine=False, track_running_stats=False),
                nn.ReLU(),
            )

        self.gate_value = block(1, 1)
        self.gate_control = block(3, channels)
        self.gate_output = block(3, channels)
        hidden = max(1, channels // self.config.reduction)
        self.short_term = nn.Sequential(
            nn.Conv1d(channels, hidden, self.config.short_kernel, padding=self.config.short_kernel // 2),
            nn.ReLU(),
            nn.Conv1d(hidden, channels, self.config.short_kernel, padding=self.config.short_kernel // 2),
            nn.Sigmoid(),
        )
        temporal_hidden = max(1, int(frames * self.config.temporal_hidden_ratio))
        self.kernel_generator = nn.Sequential(
            nn.Linear(frames, temporal_hidden),
            nn.ReLU(),
            nn.Linear(temporal_hidden, self.config.dynamic_kernel),
        )


class Stage4ZeroInitACA(nn.Module):
    """Parallel Stage 4 LSTA + TSCI with per-channel zero-initialized residual gates."""

    def __init__(self, lsta: Stage4SeparableLSTA, tsci: TSCI, channels: int = STAGE4_CHANNELS) -> None:
        super().__init__()
        self.lsta = lsta
        self.tsci = tsci
        self.gamma_lsta = nn.Parameter(torch.zeros(1, channels, 1, 1, 1))
        self.gamma_tsci = nn.Parameter(torch.zeros(1, channels, 1, 1, 1))

    def forward(self, x: Tensor) -> Tensor:
        need(
            x.ndim == 5
            and x.shape[1] == STAGE4_CHANNELS
            and x.shape[2] == STAGE4_FRAMES,
            f"Expected Stage 4 tensor [B, {STAGE4_CHANNELS}, {STAGE4_FRAMES}, H, W], got {tuple(x.shape)}",
        )
        lsta_out = self.lsta(x)
        tsci_out = self.tsci(x)
        return x + self.gamma_lsta * lsta_out + self.gamma_tsci * tsci_out


class Swin3DTStage4ACA(nn.Module):
    """Wraps Swin3DTBinary50DynamicPos (8-class) with Stage 4 zero-init residual LSTA + TSCI."""

    def __init__(self, backbone: Swin3DTBinary50DynamicPos, stage4_aca: Stage4ZeroInitACA) -> None:
        super().__init__()
        self.backbone = backbone
        self.stage4_aca = stage4_aca
        self.model_variant = VARIANT

    def forward(self, x: Tensor) -> Tensor:
        self.backbone.validate_input(x)
        h = self.backbone.patch_embed(x)
        h = self.backbone.pos_drop(h)
        h = self.backbone.features(h)
        h = self.backbone.norm(h)
        h = h.permute(0, 4, 1, 2, 3)  # [B, 768, 25, 4, 5]
        h = self.stage4_aca(h)
        h = self.backbone.avgpool(h)
        h = torch.flatten(h, 1)
        return self.backbone.head(h)


def validate_architecture(model: nn.Module) -> dict[str, Any]:
    need(isinstance(model, Swin3DTStage4ACA), f"Expected Swin3DTStage4ACA, got {type(model).__name__}")
    need(isinstance(model.backbone, Swin3DTBinary50DynamicPos), "Expected Swin3DTBinary50DynamicPos backbone")
    need(isinstance(model.stage4_aca, Stage4ZeroInitACA), "Expected Stage4ZeroInitACA module")
    need(isinstance(model.stage4_aca.lsta, Stage4SeparableLSTA), "Expected Stage4SeparableLSTA")
    need(isinstance(model.stage4_aca.tsci, TSCI), "Expected TSCI")

    backbone_bn = sum(
        1 for m in model.backbone.modules() if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d))
    )
    tsci_bn = sum(
        1 for m in model.stage4_aca.tsci.modules() if isinstance(m, nn.BatchNorm2d)
    )
    total_bn = sum(
        1 for m in model.modules() if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d))
    )
    ln_count = sum(1 for m in model.modules() if isinstance(m, nn.LayerNorm))
    in_count = sum(1 for m in model.modules() if isinstance(m, nn.InstanceNorm3d))
    dyn_attn_count = sum(1 for m in model.modules() if isinstance(m, DynamicPosShiftedWindowAttention3d))
    sd_layers = [m for m in model.modules() if isinstance(m, StochasticDepth)]

    need(backbone_bn == 0, f"Expected 0 backbone BatchNorm layers, found {backbone_bn}")
    need(tsci_bn == EXPECTED_BATCHNORM_COUNT and total_bn == EXPECTED_BATCHNORM_COUNT,
         f"Expected {EXPECTED_BATCHNORM_COUNT} TSCI BatchNorm2d layers, found tsci={tsci_bn}, total={total_bn}")
    need(ln_count == EXPECTED_LAYERNORM_COUNT, f"Expected {EXPECTED_LAYERNORM_COUNT} LayerNorm layers, found {ln_count}")
    need(in_count == EXPECTED_INSTANCENORM_COUNT, f"Expected {EXPECTED_INSTANCENORM_COUNT} InstanceNorm3d layers, found {in_count}")
    need(dyn_attn_count == SWIN3D_T_NUM_BLOCKS, f"Expected {SWIN3D_T_NUM_BLOCKS} dynamic attn blocks, found {dyn_attn_count}")
    need(len(sd_layers) == EXPECTED_STOCHASTIC_DEPTH_COUNT, f"Expected {EXPECTED_STOCHASTIC_DEPTH_COUNT} StochasticDepth layers")
    need(
        isinstance(model.backbone.head, nn.Linear)
        and model.backbone.head.in_features == STAGE4_CHANNELS
        and model.backbone.head.out_features == NUM_CLASSES,
        f"Expected Linear({STAGE4_CHANNELS}, {NUM_CLASSES}) 8-class head",
    )

    lsta_params = sum(p.numel() for p in model.stage4_aca.lsta.parameters())
    tsci_params = sum(p.numel() for p in model.stage4_aca.tsci.parameters())
    gamma_params = model.stage4_aca.gamma_lsta.numel() + model.stage4_aca.gamma_tsci.numel()
    stage4_aca_params = sum(p.numel() for p in model.stage4_aca.parameters())
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    need(lsta_params == EXPECTED_LSTA_PARAMS, f"Unexpected LSTA params: {lsta_params} != {EXPECTED_LSTA_PARAMS}")
    need(tsci_params == EXPECTED_TSCI_PARAMS, f"Unexpected TSCI params: {tsci_params} != {EXPECTED_TSCI_PARAMS}")
    need(gamma_params == EXPECTED_GAMMA_PARAMS, f"Unexpected gamma params: {gamma_params} != {EXPECTED_GAMMA_PARAMS}")
    need(stage4_aca_params == EXPECTED_STAGE4_ACA_PARAMS, f"Unexpected Stage4ACA params: {stage4_aca_params}")
    need(
        total_params == EXPECTED_TOTAL_PARAMS and trainable_params == EXPECTED_TOTAL_PARAMS,
        f"Unexpected param counts: total={total_params}, trainable={trainable_params}",
    )

    return {
        "backbone_batchnorm_count": backbone_bn,
        "tsci_batchnorm_count": tsci_bn,
        "layernorm_count": ln_count,
        "lsta_instancenorm_count": in_count,
        "dynamic_attn_blocks": dyn_attn_count,
        "stochastic_depth_count": len(sd_layers),
        "stochastic_depth_p_range": [float(sd_layers[0].p), float(sd_layers[-1].p)],
        "head_out_features": NUM_CLASSES,
        "stage4_aca_lsta_params": lsta_params,
        "stage4_aca_tsci_params": tsci_params,
        "stage4_aca_gamma_params": gamma_params,
        "stage4_aca_total_params": stage4_aca_params,
        "total_params": total_params,
        "trainable_params": trainable_params,
    }


def training_mode(model: nn.Module) -> None:
    """Train mode: Swin3D-T LayerNorm/StochasticDepth + Stage 4 LSTA InstanceNorm + TSCI trainable BN2d."""
    model.train()
    validate_architecture(model)


def _tensor_sha256(t: Tensor) -> str:
    return hashlib.sha256(t.detach().cpu().numpy().tobytes()).hexdigest()


def initialized(variant: str = VARIANT, seed: int = SEED) -> tuple[Swin3DTStage4ACA, dict[str, Any]]:
    """Build pretrained Swin3D-T 8-class + Stage 4 zero-init residual LSTA + TSCI.

    Preserves the exact post-init global CPU and CUDA RNG state of `base_swin.initialized`
    by isolating Stage 4 ACA construction inside `torch.random.fork_rng` over CPU + CUDA.
    """
    need(variant == VARIANT, f"Only {VARIANT} is supported, got {variant!r}")
    need(int(seed) == SEED, f"Only seed {SEED} is supported, got {seed!r}")

    backbone, base_meta = base_swin.initialized(base_swin.VARIANT, SEED)

    cuda_devices = list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []
    with torch.random.fork_rng(devices=cuda_devices):
        torch.manual_seed(LSTA_SEED)
        lsta = Stage4SeparableLSTA(channels=STAGE4_CHANNELS, frames=STAGE4_FRAMES)
        torch.manual_seed(TSCI_SEED)
        tsci = TSCI()
        stage4_aca = Stage4ZeroInitACA(lsta=lsta, tsci=tsci, channels=STAGE4_CHANNELS)

    model = Swin3DTStage4ACA(backbone=backbone, stage4_aca=stage4_aca)
    arch = validate_architecture(model)

    gamma_lsta_zero = bool(torch.equal(model.stage4_aca.gamma_lsta.detach(), torch.zeros_like(model.stage4_aca.gamma_lsta)))
    gamma_tsci_zero = bool(torch.equal(model.stage4_aca.gamma_tsci.detach(), torch.zeros_like(model.stage4_aca.gamma_tsci)))
    need(gamma_lsta_zero and gamma_tsci_zero, "Expected exact zero initialization for gamma_lsta and gamma_tsci")

    metadata = {
        **base_meta,
        "model_variant": VARIANT,
        "variant": variant,
        "normalization_policy": NORM_POLICY,
        "stage4_aca": {
            "placement": "after_backbone_norm_and_permute_before_avgpool_shape_B_768_25_4_5",
            "residual_formula": "y = x + gamma_lsta * lsta(x) + gamma_tsci * tsci(x)",
            "lsta_seed": LSTA_SEED,
            "tsci_seed": TSCI_SEED,
            "lsta_frames": STAGE4_FRAMES,
            "lsta_channels": STAGE4_CHANNELS,
            "gamma_lsta_all_zero": gamma_lsta_zero,
            "gamma_tsci_all_zero": gamma_tsci_zero,
            "lsta_gate_value_sha256": _tensor_sha256(model.stage4_aca.lsta.gate_value[0].weight),
            "tsci_channel_conv_sha256": _tensor_sha256(model.stage4_aca.tsci.channel.conv.weight),
        },
        "architecture": arch,
    }
    return model, metadata
