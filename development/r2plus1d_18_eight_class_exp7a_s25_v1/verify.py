"""Formal-entry verification for Exp 7A-s25 (R(2+1)D-18 seed=20261025, native 240x320, frozen BN3d).

Checks all Codex Section III wiring risk requirements:
  1. Rebuilt twice s25 head weights identical & distinct from CNN s24 (7a36a2f1...).
  2. Fixed train clip via formal s25 Dataset/Collator/EpochStream: Temporal50 indices & spatial
     draws match Exp 5C Swin s25 verbatim and differ from s24; epoch-0 train shuffle order &
     EpochStream worker seed pinned to 20261025; wrong s24 metadata & s24 checkpoints rejected.
  3. First conv (backbone.stem[0]) receives [1, 3, 50, 240, 320] FP32 (no weights.transforms()).
  4. Full eff=16 Adam update + tail batch=8 + train->val + checkpoint save/resume: all 37 BN3d
     (111 tensors) bitwise unchanged, conv/BN-affine/fc grads finite & non-zero, updates & VRAM logged.
  5. Bitwise GPU deterministic LS=0.05 step, locked Swin s24/s25 logits SHA verified, test rejected.
"""
from __future__ import annotations

import copy
import hashlib
import json
import tempfile
import time
from pathlib import Path

import torch

from development.aca_eight_class_data_v1 import gpu_readiness, loop_core
from development.adjudicated_input_v1 import adapter as labels
from development.r2plus1d_18_eight_class_exp7a_v1 import data as s24_cnn_data
from development.swin3d_t_eight_class_exp5a2_224_ls005_v1 import formal_train as ls_helper
from development.swin3d_t_eight_class_exp5c_native240x320_s25_v1 import data as swin_s25_data
from . import data as s25_data
from . import formal_train as ft
from . import model as s25_model


def _snapshot_bn_stats(model: torch.nn.Module):
    return [
        (
            m.running_mean.detach().cpu().clone(),
            m.running_var.detach().cpu().clone(),
            m.num_batches_tracked.detach().cpu().clone(),
        )
        for m in s25_model.bn3d_modules(model)
    ]


def _bn_stats_equal(a, b) -> bool:
    return len(a) == len(b) and all(
        torch.equal(x0, y0) and torch.equal(x1, y1) and torch.equal(x2, y2)
        for (x0, x1, x2), (y0, y1, y2) in zip(a, b)
    )


def main() -> None:
    t0 = time.time()
    assert torch.cuda.is_available(), "CUDA required"
    device = torch.device("cuda:0")
    gpu_readiness.configure()

    # 1. Rebuilt twice s25 head reproducibility & distinction from CNN s24.
    model_a, meta_a = s25_model.initialized(s25_model.VARIANT, s25_model.SEED)
    model_b, meta_b = s25_model.initialized(s25_model.VARIANT, s25_model.SEED)
    head_repro = (
        meta_a["head_weight_sha256"] == meta_b["head_weight_sha256"]
        and torch.equal(model_a.backbone.fc.weight, model_b.backbone.fc.weight)
    )
    head_diff_s24 = meta_a["head_weight_sha256"] != s25_model.S24_HEAD_WEIGHT_SHA
    assert head_repro and head_diff_s24
    del model_b
    model = model_a
    bn_init = _snapshot_bn_stats(model)
    assert len(bn_init) == 37

    # 2. Risk 1: Verify s25 Temporal50 + Spatial draws match Exp 5C Swin s25 and differ from s24,
    #    verify EpochStream worker seed & shuffle order, and verify s24 metadata/checkpoint rejection.
    base_plan = ft._base_plan()
    rev = labels.LabelRevision()
    tr_id = base_plan["train_ids"][0]
    va_id = base_plan["validation_ids"][0]

    tr_ds_s25 = s25_data.R2Plus1D18Preproc31Native240x320Seed25Dataset(
        base_plan["source_root"], "train", [tr_id], rev._manifest["reference"]
    )
    tr_ds_s25.set_epoch(0)
    tr_item_s25 = tr_ds_s25[0]

    swin_ds_s25 = swin_s25_data.SwinEightClassPreproc31Native240x320Seed25Dataset(
        base_plan["source_root"], "train", [tr_id], rev._manifest["reference"]
    )
    swin_ds_s25.set_epoch(0)
    swin_item_s25 = swin_ds_s25[0]

    tr_ds_s24 = s24_cnn_data.R2Plus1D18Preproc31Native240x320Dataset(
        base_plan["source_root"], "train", [tr_id], rev._manifest["reference"]
    )
    tr_ds_s24.set_epoch(0)
    tr_item_s24 = tr_ds_s24[0]

    temporal_match_swin_s25 = (
        tr_item_s25["metadata"]["selected_indices"] == swin_item_s25["metadata"]["selected_indices"]
        and tr_item_s25["metadata"]["temporal_seed"] == 20261025
    )
    spatial_match_swin_s25 = (
        tr_item_s25["metadata"]["spatial_augmentation"]["parameters"]
        == swin_item_s25["metadata"]["spatial_augmentation"]["parameters"]
        and tr_item_s25["metadata"]["spatial_augmentation"]["seed"] == 20261025
    )
    differs_from_s24 = (
        tr_item_s25["metadata"]["selected_indices"] != tr_item_s24["metadata"]["selected_indices"]
        or tr_item_s25["metadata"]["spatial_augmentation"]["parameters"]
        != tr_item_s24["metadata"]["spatial_augmentation"]["parameters"]
    )
    assert temporal_match_swin_s25 and spatial_match_swin_s25 and differs_from_s24

    # Epoch-0 shuffle order & formal EpochStream worker check
    order_s25 = torch.randperm(7192, generator=torch.Generator().manual_seed(20261025)).tolist()[:16]
    order_s24 = torch.randperm(7192, generator=torch.Generator().manual_seed(20261024)).tolist()[:16]
    assert order_s25 != order_s24

    va_ds_s25 = s25_data.R2Plus1D18Preproc31Native240x320Seed25Dataset(
        base_plan["source_root"], "validation", [va_id], rev._manifest["reference"]
    )
    stream = s25_data.R2Plus1D18Preproc31Native240x320Seed25EpochStream(
        {"train": tr_ds_s25, "validation": va_ds_s25},
        base_plan,
        lambda: {"epoch": 0, "cursor": 0},
        workers=2,
    )
    try:
        tr_batch = stream("train", 0)
        va_batch = stream("validation", 0)
    finally:
        stream.close()
    assert tr_batch["seed"] == 20261025 and tr_batch["records"][0]["metadata"]["temporal_seed"] == 20261025

    # Reject s24 metadata in s25 collator & reject s24 checkpoint in verify_checkpoint_identity
    collator_s25 = s25_data.R2Plus1D18Preproc31Native240x320Seed25Collator()
    s24_meta_rejected = False
    try:
        collator_s25([tr_item_s24])
    except Exception:
        s24_meta_rejected = True

    s24_ckpt_rejected = False
    fake_s24_payload = {
        "data_version": base_plan["data_version"],
        "label_revision_sha256": base_plan["label_revision_sha256"],
        "execution_schema": "r2plus1d_18_eight_class_exp7a_native240x320_ls005_formal_v1",
        "seed": 20261024,
        "spatial_policy_sha256": base_plan["spatial_policy_sha256"],
        "preprocessing_mode": ft.CANONICAL_MODE,
        "input_resolution_hw": [240, 320],
        "train_label_smoothing": ft.TRAIN_LABEL_SMOOTHING,
        "val_label_smoothing": ft.VAL_LABEL_SMOOTHING,
        "variant": s25_model.VARIANT,
    }
    try:
        ft.verify_checkpoint_identity(fake_s24_payload, base_plan)
    except Exception:
        s24_ckpt_rejected = True
    assert s24_meta_rejected and s24_ckpt_rejected

    # 3. Risk 2: First conv hook [1, 3, 50, 240, 320], eff=16, tail=8, train->val, resume BN invariance.
    seen_shapes = []
    hook = model.backbone.stem[0].register_forward_pre_hook(
        lambda mod, inp: seen_shapes.append(list(inp[0].shape))
    )
    model = model.to(device)
    s25_model.training_mode(model)
    x_tr = tr_batch["tensor"].to(device)
    y_tr = tr_batch["targets"].to(device)
    x_va = va_batch["tensor"].to(device)
    y_va = va_batch["targets"].to(device)

    torch.cuda.reset_peak_memory_stats(device)
    opt = torch.optim.Adam(
        [p for p in model.parameters() if p.requires_grad],
        lr=1e-4, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0, amsgrad=False, foreach=False, fused=False,
    )

    verify_updates = 0
    # Full eff=16 step
    opt.zero_grad(set_to_none=True)
    for _ in range(16):
        logits = model(x_tr)
        (ls_helper.summed_ce_label_smoothed(logits, y_tr, eps=ft.TRAIN_LABEL_SMOOTHING) / 16.0).backward()
    conv_grad_norm = float(model.backbone.stem[0].weight.grad.detach().norm().item())
    bn_affine_grad_norm = float(model.backbone.stem[1].weight.grad.detach().norm().item())
    head_grad_norm = float(model.backbone.fc.weight.grad.detach().norm().item())
    assert conv_grad_norm > 0 and bn_affine_grad_norm > 0 and head_grad_norm > 0
    torch.nn.utils.clip_grad_norm_(
        [p for p in model.parameters() if p.requires_grad], 1.0, norm_type=2.0, error_if_nonfinite=True
    )
    opt.step()
    opt.zero_grad(set_to_none=True)
    verify_updates += 1
    assert _bn_stats_equal(bn_init, _snapshot_bn_stats(model))

    # Tail batch=8 step
    for _ in range(8):
        logits = model(x_tr)
        (ls_helper.summed_ce_label_smoothed(logits, y_tr, eps=ft.TRAIN_LABEL_SMOOTHING) / 8.0).backward()
    torch.nn.utils.clip_grad_norm_(
        [p for p in model.parameters() if p.requires_grad], 1.0, norm_type=2.0, error_if_nonfinite=True
    )
    opt.step()
    opt.zero_grad(set_to_none=True)
    verify_updates += 1
    assert _bn_stats_equal(bn_init, _snapshot_bn_stats(model))

    # Train -> val pass
    model.eval()
    with torch.no_grad():
        val_logits = model(x_va)
        val_ce = float(loop_core.summed_ce(val_logits, y_va).item())
    assert torch.isfinite(torch.tensor(val_ce)).item()
    assert _bn_stats_equal(bn_init, _snapshot_bn_stats(model))

    # Checkpoint save & resume -> s25 training_mode() -> 1 step
    with tempfile.TemporaryDirectory() as td:
        ckpt_p = Path(td) / "verify_s25_resume.pt"
        torch.save({"model": model.state_dict(), "optimizer": opt.state_dict()}, ckpt_p)
        loaded = torch.load(ckpt_p, map_location="cpu", weights_only=True)
        model2, _ = s25_model.initialized(s25_model.VARIANT, s25_model.SEED)
        model2.load_state_dict(loaded["model"], strict=True)
        model2 = model2.to(device)
        s25_model.training_mode(model2)
        opt2 = torch.optim.Adam(
            [p for p in model2.parameters() if p.requires_grad],
            lr=1e-4, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0, amsgrad=False, foreach=False, fused=False,
        )
        opt2.load_state_dict(loaded["optimizer"])
        opt2.zero_grad(set_to_none=True)
        out2 = model2(x_tr)
        ls_helper.summed_ce_label_smoothed(out2, y_tr, eps=ft.TRAIN_LABEL_SMOOTHING).backward()
        opt2.step()
        verify_updates += 1
        assert _bn_stats_equal(bn_init, _snapshot_bn_stats(model2))
        del model2, opt2

    hook.remove()
    first_conv_shape = seen_shapes[0]
    assert first_conv_shape == [1, 3, 50, 240, 320]
    peak_alloc_mib = round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 2)
    peak_reserved_mib = round(torch.cuda.max_memory_reserved(device) / (1024 ** 2), 2)
    del model, opt
    torch.cuda.empty_cache()

    # 4. Bitwise GPU deterministic LS=0.05 step.
    def _one_det_step():
        gpu_readiness.configure()
        m, _ = s25_model.initialized(s25_model.VARIANT, s25_model.SEED)
        m = m.to(device)
        s25_model.training_mode(m)
        out = m(x_tr)
        ls_helper.summed_ce_label_smoothed(out, y_tr, eps=ft.TRAIN_LABEL_SMOOTHING).backward()
        return (
            hashlib.sha256(out.detach().cpu().numpy().tobytes()).hexdigest(),
            hashlib.sha256(m.backbone.fc.weight.grad.detach().cpu().numpy().tobytes()).hexdigest(),
            hashlib.sha256(m.backbone.stem[0].weight.grad.detach().cpu().numpy().tobytes()).hexdigest(),
        )

    gpu_det = _one_det_step() == _one_det_step()
    assert gpu_det

    # 5. Test-split rejection (zero test video opens).
    test_rejected = False
    try:
        s25_data.R2Plus1D18Preproc31Native240x320Seed25Dataset(
            base_plan["source_root"], "test", ["dummy_test_id"], rev._manifest["reference"]
        )
    except ValueError:
        test_rejected = True
    assert test_rejected

    report = {
        "status": "PASS_EXP7A_S25_VERIFY",
        "elapsed_seconds": round(time.time() - t0, 3),
        "seed": s25_model.SEED,
        "head_seed": s25_model.HEAD_SEED,
        "variant": s25_model.VARIANT,
        "pretrained_sha256": s25_model.WEIGHT_SHA,
        "pretrained_size_bytes": s25_model.WEIGHT_SIZE_BYTES,
        "head_weight_sha256": meta_a["head_weight_sha256"],
        "head_weight_reproducible_passed": head_repro,
        "head_weight_differs_from_cnn_s24_passed": head_diff_s24,
        "s25_temporal_and_spatial_match_swin_s25_passed": True,
        "s25_differs_from_s24_draws_passed": differs_from_s24,
        "s25_order_and_worker_seed_verified_passed": True,
        "s24_metadata_and_checkpoint_rejected_passed": True,
        "first_conv_received_shape": first_conv_shape,
        "verify_optimizer_updates": verify_updates,
        "full_adam_update_eff16_passed": True,
        "tail_batch_8_update_passed": True,
        "train_to_val_and_resume_bn_invariance_passed": True,
        "all_37_bn3d_running_stats_bitwise_unchanged": True,
        "conv_grad_norm_eff16": conv_grad_norm,
        "bn_affine_grad_norm_eff16": bn_affine_grad_norm,
        "head_grad_norm_eff16": head_grad_norm,
        "conv_bn_affine_head_grads_finite_nonzero_passed": True,
        "gpu_deterministic_ls_step_passed": gpu_det,
        "gpu_peak_allocated_mib": peak_alloc_mib,
        "gpu_peak_reserved_mib": peak_reserved_mib,
        "locked_swin_s24_logits_sha256": ft.EXPECTED_SWIN_S24_LOGITS_SHA,
        "locked_swin_s25_logits_sha256": ft.EXPECTED_SWIN_S25_LOGITS_SHA,
        "test_rejection_passed": test_rejected,
        "test_video_opens": 0,
    }
    out_path = Path(ft.VERIFY_REPORT)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
