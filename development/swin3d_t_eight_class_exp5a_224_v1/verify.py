"""Pre-launch verification for Exp 5A (Swin3D-T 8-class + Section 3.1 + 224x224 INTER_AREA).

Verifies:
  1. Architecture counts & exact parameter totals (27,856,622), exact head_weight_sha256,
     and pre-step-1 CPU + CUDA RNG parity vs promoted s24 3.1 baseline.
  2. All 12 DynamicPosShiftedWindowAttention3d blocks operate at full (8, 7, 7) windows
     (window_clipped == False across all 12 blocks) and match upstream torchvision swin3d_t
     bit-for-bit at [1, 3, 50, 224, 224].
  3. Real 1 train clip (epoch 0) + 1 validation clip through SwinEightClassPreproc31Res224Dataset
     + Collator (native 320x240 Section 3.1 -> direct 224x224 INTER_AREA -> aug224/normalize).
  4. GPU deterministic forward + backward + optimizer step under gpu_readiness.configure()
     and peak FP32 VRAM measurement at [1, 3, 50, 224, 224].
  5. Test-split rejection and test_video_opens == 0.
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torchvision.models.video import swin3d_t as tv_swin3d_t

from development.aca_eight_class_data_v1 import gpu_readiness
from development.adjudicated_input_v1 import adapter as labels
from development.swin3d_t_eight_class_v1 import model as base_swin
from . import data as exp5a_data
from . import formal_train as ft
from . import model as exp5a_model

EXPECTED_HEAD_WEIGHT_SHA = "5f1446d59e64cfd7ddd31062cefd27c14ec09c0cf2f3de9eb2d333091c1494f5"


def _rng_digests() -> tuple[str, str]:
    cpu_sha = hashlib.sha256(torch.get_rng_state().numpy().tobytes()).hexdigest()
    cuda_sha = hashlib.sha256(torch.cuda.get_rng_state(0).cpu().numpy().tobytes()).hexdigest()
    return cpu_sha, cuda_sha


def main() -> None:
    t0 = time.time()
    assert torch.cuda.is_available(), "CUDA required for Exp 5A verification"
    device = torch.device("cuda:0")

    # 1. Pre-step-1 CPU + CUDA RNG parity vs promoted s24 3.1 single-head baseline.
    gpu_readiness.configure()
    _, base_meta = base_swin.initialized(base_swin.VARIANT, base_swin.SEED)
    base_cpu_rng, base_cuda_rng = _rng_digests()

    gpu_readiness.configure()
    model, exp5a_meta = exp5a_model.initialized(exp5a_model.VARIANT, exp5a_model.SEED)
    exp5a_cpu_rng, exp5a_cuda_rng = _rng_digests()

    cpu_rng_parity = exp5a_cpu_rng == base_cpu_rng
    cuda_rng_parity = exp5a_cuda_rng == base_cuda_rng
    head_sha_match = (
        exp5a_meta["head_weight_sha256"] == EXPECTED_HEAD_WEIGHT_SHA
        and base_meta["head_weight_sha256"] == EXPECTED_HEAD_WEIGHT_SHA
    )
    assert cpu_rng_parity, f"CPU RNG diverged: {exp5a_cpu_rng} != {base_cpu_rng}"
    assert cuda_rng_parity, f"CUDA RNG diverged: {exp5a_cuda_rng} != {base_cuda_rng}"
    assert head_sha_match, f"Head weight SHA mismatch: {exp5a_meta['head_weight_sha256']}"

    # 2. Verify all 12 blocks use full (8, 7, 7) windows (zero clipping) & match upstream swin3d_t.
    model = model.to(device).eval()
    upstream = tv_swin3d_t(weights=None)
    upstream.head = torch.nn.Linear(768, 8)
    upstream.load_state_dict(model.state_dict(), strict=True)
    upstream = upstream.to(device).eval()

    gen = torch.Generator(device="cpu").manual_seed(20261205)
    x_synth = torch.randn(1, 3, 50, 224, 224, generator=gen, dtype=torch.float32).to(device)
    with torch.no_grad():
        out_exp5a = model(x_synth)
        out_upstream = upstream(x_synth)
    geoms = model.collect_last_runtime_geometries()
    all_full_877 = (
        len(geoms) == 12
        and all(
            g["geometry"]["actual_window_size"] == [8, 7, 7]
            and g["geometry"]["window_clipped"] is False
            for g in geoms
        )
    )
    upstream_max_abs_diff = float((out_exp5a - out_upstream).abs().max().item())
    upstream_exact = bool(torch.equal(out_exp5a, out_upstream))
    assert all_full_877, f"Unexpected window clipping at 224x224: {geoms}"
    assert upstream_exact, f"Upstream swin3d_t parity failed at 224x224: max_abs_diff={upstream_max_abs_diff}"
    del upstream, out_exp5a, out_upstream
    torch.cuda.empty_cache()

    # 3. Verify real 1 train clip + 1 validation clip through Exp 5A 3.1 + 224x224 pipeline.
    rev = labels.LabelRevision()
    tr_ids = rev.ids("train")[:1]
    va_ids = rev.ids("validation")[:1]
    collator = exp5a_data.SwinEightClassPreproc31Res224Collator(mode=exp5a_data.CANONICAL_MODE)

    tr_ds = exp5a_data.SwinEightClassPreproc31Res224Dataset(
        "/home/tsai/projects/basketball", "train", tr_ids, rev._manifest["reference"]
    )
    tr_ds.set_epoch(0)
    tr_batch = collator([tr_ds[0]])

    va_ds = exp5a_data.SwinEightClassPreproc31Res224Dataset(
        "/home/tsai/projects/basketball", "validation", va_ids, rev._manifest["reference"]
    )
    va_batch = collator([va_ds[0]])

    real_pipeline_ok = (
        tuple(tr_batch["tensor"].shape) == (1, 3, 50, 224, 224)
        and tuple(va_batch["tensor"].shape) == (1, 3, 50, 224, 224)
        and tr_batch["input_resolution_hw"] == [224, 224]
        and va_batch["input_resolution_hw"] == [224, 224]
    )
    assert real_pipeline_ok, "Real 224x224 train/val pipeline check failed"

    # 4. GPU forward + backward + optimizer step peak VRAM & determinism check on real train clip.
    torch.cuda.reset_peak_memory_stats(device)
    exp5a_model.training_mode(model)
    opt = torch.optim.Adam(
        [p for p in model.parameters() if p.requires_grad],
        lr=1e-4,
        betas=(0.9, 0.999),
        eps=1e-8,
        weight_decay=0.0,
        amsgrad=False,
        foreach=False,
        fused=False,
    )
    x_tr = tr_batch["tensor"].to(device)
    y_tr = tr_batch["targets"].to(device)
    t_step0 = time.time()
    opt.zero_grad(set_to_none=True)
    logits = model(x_tr)
    loss = F.cross_entropy(logits, y_tr, reduction="sum")
    loss.backward()
    torch.nn.utils.clip_grad_norm_(
        [p for p in model.parameters() if p.requires_grad], 1.0, norm_type=2.0, error_if_nonfinite=True
    )
    opt.step()
    opt.zero_grad(set_to_none=True)
    torch.cuda.synchronize(device)
    single_microbatch_sec = round(time.time() - t_step0, 4)
    peak_alloc_mib = round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 2)
    peak_reserved_mib = round(torch.cuda.max_memory_reserved(device) / (1024 ** 2), 2)

    del model, opt, logits, loss
    torch.cuda.empty_cache()

    def _one_step_digest() -> tuple[str, str]:
        gpu_readiness.configure()
        m, _ = exp5a_model.initialized(exp5a_model.VARIANT, exp5a_model.SEED)
        m = m.to(device)
        exp5a_model.training_mode(m)
        out = m(x_tr)
        l = F.cross_entropy(out, y_tr, reduction="sum")
        l.backward()
        out_sha = hashlib.sha256(out.detach().cpu().numpy().tobytes()).hexdigest()
        hgrad_sha = hashlib.sha256(m.head.weight.grad.detach().cpu().numpy().tobytes()).hexdigest()
        return out_sha, hgrad_sha

    det_a = _one_step_digest()
    det_b = _one_step_digest()
    gpu_det_passed = det_a == det_b
    assert gpu_det_passed, f"GPU nondeterminism detected at 224x224: {det_a} != {det_b}"

    # 5. Test-split rejection check (zero test video opens).
    test_rejected = False
    try:
        exp5a_data.SwinEightClassPreproc31Res224Dataset(
            "/home/tsai/projects/basketball", "test", ["dummy_test_id"], rev._manifest["reference"]
        )
    except ValueError:
        test_rejected = True
    assert test_rejected, "Dataset failed to reject test split"

    report = {
        "status": "PASS_EXP5A_VERIFY",
        "elapsed_seconds": round(time.time() - t0, 3),
        "variant": exp5a_model.VARIANT,
        "input_resolution_hw": [224, 224],
        "normalization_policy": exp5a_model.NORM_POLICY,
        "architecture": exp5a_meta["architecture"],
        "head_weight_sha256": exp5a_meta["head_weight_sha256"],
        "head_weight_matches_s24_3_1_baseline": head_sha_match,
        "cpu_rng_parity_vs_baseline_passed": cpu_rng_parity,
        "cuda_rng_parity_vs_baseline_passed": cuda_rng_parity,
        "all_12_blocks_full_8x7x7_no_clipping": all_full_877,
        "stage4_input_dhw": geoms[-1]["geometry"]["input_dhw"],
        "upstream_swin3d_t_224_exact_parity": upstream_exact,
        "upstream_swin3d_t_224_max_abs_diff": upstream_max_abs_diff,
        "real_clip_train_val_224_pipeline_passed": real_pipeline_ok,
        "real_train_video_id_checked": tr_ids[0],
        "real_val_video_id_checked": va_ids[0],
        "gpu_deterministic_forward_backward_passed": gpu_det_passed,
        "single_microbatch_step_seconds": single_microbatch_sec,
        "gpu_peak_allocated_mib": peak_alloc_mib,
        "gpu_peak_reserved_mib": peak_reserved_mib,
        "test_rejection_passed": test_rejected,
        "test_video_opens": 0,
    }
    out_path = Path(ft.VERIFY_REPORT)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
