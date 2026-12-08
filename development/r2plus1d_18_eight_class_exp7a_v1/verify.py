"""Comprehensive formal-entry verification for Exp 7A (R(2+1)D-18 native 240x320, frozen BN3d).

Verifies all four Codex launch conditions:
  1. Locked local R2Plus1D_18_Weights.KINETICS400_V1 size/SHA-256, 400-class strict=True load,
     222 non-fc bitwise match, isolated Linear(512, 8) zero-bias head.
  2. Real 1-clip train & 1-clip val decode -> first conv layer (backbone.stem[0]) hook confirms
     exact [1, 3, 50, 240, 320] FP32 input (no torchvision 128x171/112x112 transforms) +
     exact spatial draw parity vs Exp 5C aug240.
  3. Full Adam update (grad_accum=16), tail batch=8 update, train->validation pass, and
     checkpoint save/resume: ALL 37 BN3d running_mean/running_var/num_batches_tracked remain
     bitwise unchanged while conv, BN affine, and fc head all receive finite non-zero gradients.
  4. Bitwise GPU deterministic LS=0.05 step, exact peak VRAM, and test-split rejection (0 opens).
"""
from __future__ import annotations

import hashlib
import json
import tempfile
import time
from pathlib import Path

import torch

from development.aca_eight_class_data_v1 import gpu_readiness, loop_core
from development.adjudicated_input_v1 import adapter as labels
from development.swin3d_t_eight_class_exp5a2_224_ls005_v1 import formal_train as ls_helper
from development.swin3d_t_eight_class_exp5c_native240x320_v1 import augment as aug240_swin
from . import augment as aug_r2p1d
from . import data as exp7a_data
from . import formal_train as ft
from . import model as exp7a_model


def _snapshot_bn_stats(model: torch.nn.Module) -> list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    return [
        (
            m.running_mean.detach().cpu().clone(),
            m.running_var.detach().cpu().clone(),
            m.num_batches_tracked.detach().cpu().clone(),
        )
        for m in exp7a_model.bn3d_modules(model)
    ]


def _bn_stats_equal(a, b) -> bool:
    if len(a) != len(b):
        return False
    return all(
        torch.equal(x0, y0) and torch.equal(x1, y1) and torch.equal(x2, y2)
        for (x0, x1, x2), (y0, y1, y2) in zip(a, b)
    )


def main() -> None:
    t0 = time.time()
    assert torch.cuda.is_available(), "CUDA required"
    device = torch.device("cuda:0")
    gpu_readiness.configure()

    # 1. Build model from locked weights & snapshot all 37 BN3d running statistics.
    model, meta = exp7a_model.initialized(exp7a_model.VARIANT, exp7a_model.SEED)
    bn_init = _snapshot_bn_stats(model)
    assert len(bn_init) == 37

    # 2. Real 1-clip train & val decode + first conv hook confirming [1, 3, 50, 240, 320].
    base_plan = ft._base_plan()
    rev = labels.LabelRevision()
    tr_id = base_plan["train_ids"][0]
    va_id = base_plan["validation_ids"][0]
    tr_ds = exp7a_data.R2Plus1D18Preproc31Native240x320Dataset(
        base_plan["source_root"], "train", [tr_id], rev._manifest["reference"]
    )
    tr_ds.set_epoch(0)
    tr_item = tr_ds[0]
    va_ds = exp7a_data.R2Plus1D18Preproc31Native240x320Dataset(
        base_plan["source_root"], "validation", [va_id], rev._manifest["reference"]
    )
    va_item = va_ds[0]
    collator = exp7a_data.R2Plus1D18Preproc31Native240x320Collator()
    tr_batch = collator([tr_item])
    va_batch = collator([va_item])
    draw_parity = aug_r2p1d.parameters(exp7a_model.SEED, 0, tr_id) == aug240_swin.parameters(
        exp7a_model.SEED, 0, tr_id
    )
    assert (
        tuple(tr_batch["tensor"].shape) == (1, 3, 50, 240, 320)
        and tuple(va_batch["tensor"].shape) == (1, 3, 50, 240, 320)
        and draw_parity
    )

    seen_shapes = []
    hook = model.backbone.stem[0].register_forward_pre_hook(
        lambda mod, inp: seen_shapes.append(list(inp[0].shape))
    )
    model = model.to(device)
    exp7a_model.training_mode(model)
    x_tr = tr_batch["tensor"].to(device)
    y_tr = tr_batch["targets"].to(device)
    x_va = va_batch["tensor"].to(device)
    y_va = va_batch["targets"].to(device)

    # 3. Full Adam update (eff=16 microbatch=1) + tail batch=8 + train->val + checkpoint resume!
    torch.cuda.reset_peak_memory_stats(device)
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

    # Full eff=16 accumulation step (reusing real train clip to test exact micro1/eff16 loop)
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
    loop_core.finite_tree(model.state_dict())
    loop_core.finite_tree(opt.state_dict())
    bn_after_eff16 = _snapshot_bn_stats(model)
    assert _bn_stats_equal(bn_init, bn_after_eff16), "BN stats changed after eff=16 update"

    # Tail batch=8 accumulation step
    for _ in range(8):
        logits = model(x_tr)
        (ls_helper.summed_ce_label_smoothed(logits, y_tr, eps=ft.TRAIN_LABEL_SMOOTHING) / 8.0).backward()
    torch.nn.utils.clip_grad_norm_(
        [p for p in model.parameters() if p.requires_grad], 1.0, norm_type=2.0, error_if_nonfinite=True
    )
    opt.step()
    opt.zero_grad(set_to_none=True)
    bn_after_tail8 = _snapshot_bn_stats(model)
    assert _bn_stats_equal(bn_init, bn_after_tail8), "BN stats changed after tail=8 update"

    # Train -> Validation transition + unsmoothed val CE
    model.eval()
    with torch.no_grad():
        val_logits = model(x_va)
        val_ce = float(loop_core.summed_ce(val_logits, y_va).item())
    assert torch.isfinite(torch.tensor(val_ce)).item()
    bn_after_val = _snapshot_bn_stats(model)
    assert _bn_stats_equal(bn_init, bn_after_val), "BN stats changed after val pass"

    # Checkpoint save & resume -> enforce training_mode() -> 1 more step -> BN stats STILL identical!
    with tempfile.TemporaryDirectory() as td:
        ckpt_p = Path(td) / "verify_resume.pt"
        torch.save({"model": model.state_dict(), "optimizer": opt.state_dict()}, ckpt_p)
        loaded = torch.load(ckpt_p, map_location="cpu", weights_only=True)
        model2, _ = exp7a_model.initialized(exp7a_model.VARIANT, exp7a_model.SEED)
        model2.load_state_dict(loaded["model"], strict=True)
        model2 = model2.to(device)
        exp7a_model.training_mode(model2)
        opt2 = torch.optim.Adam(
            [p for p in model2.parameters() if p.requires_grad],
            lr=1e-4, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0, amsgrad=False, foreach=False, fused=False,
        )
        opt2.load_state_dict(loaded["optimizer"])
        opt2.zero_grad(set_to_none=True)
        out2 = model2(x_tr)
        ls_helper.summed_ce_label_smoothed(out2, y_tr, eps=ft.TRAIN_LABEL_SMOOTHING).backward()
        opt2.step()
        bn_after_resume = _snapshot_bn_stats(model2)
        assert _bn_stats_equal(bn_init, bn_after_resume), "BN stats changed after checkpoint resume"
        del model2, opt2

    hook.remove()
    first_conv_shape = seen_shapes[0]
    assert first_conv_shape == [1, 3, 50, 240, 320], f"Unexpected first conv shape: {first_conv_shape}"
    peak_alloc_mib = round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 2)
    peak_reserved_mib = round(torch.cuda.max_memory_reserved(device) / (1024 ** 2), 2)
    del model, opt
    torch.cuda.empty_cache()

    # 4. Bitwise GPU deterministic LS=0.05 forward+backward step.
    def _one_det_step():
        gpu_readiness.configure()
        m, _ = exp7a_model.initialized(exp7a_model.VARIANT, exp7a_model.SEED)
        m = m.to(device)
        exp7a_model.training_mode(m)
        out = m(x_tr)
        ls_helper.summed_ce_label_smoothed(out, y_tr, eps=ft.TRAIN_LABEL_SMOOTHING).backward()
        return (
            hashlib.sha256(out.detach().cpu().numpy().tobytes()).hexdigest(),
            hashlib.sha256(m.backbone.fc.weight.grad.detach().cpu().numpy().tobytes()).hexdigest(),
            hashlib.sha256(m.backbone.stem[0].weight.grad.detach().cpu().numpy().tobytes()).hexdigest(),
        )

    det_a = _one_det_step()
    det_b = _one_det_step()
    gpu_det = det_a == det_b
    assert gpu_det, "GPU nondeterminism detected in Exp 7A"

    # 5. Test-split rejection (zero test video opens).
    test_rejected = False
    try:
        exp7a_data.R2Plus1D18Preproc31Native240x320Dataset(
            base_plan["source_root"], "test", ["dummy_test_id"], rev._manifest["reference"]
        )
    except ValueError:
        test_rejected = True
    assert test_rejected

    report = {
        "status": "PASS_EXP7A_VERIFY",
        "elapsed_seconds": round(time.time() - t0, 3),
        "variant": exp7a_model.VARIANT,
        "pretrained_url": exp7a_model.OFFICIAL_KINETICS400_URL,
        "pretrained_local_path": str(exp7a_model.WEIGHTS),
        "pretrained_size_bytes": exp7a_model.WEIGHT_SIZE_BYTES,
        "pretrained_sha256": exp7a_model.WEIGHT_SHA,
        "head_weight_sha256": meta["head_weight_sha256"],
        "total_params": exp7a_model.EXPECTED_TOTAL_PARAMS,
        "bn3d_count": exp7a_model.EXPECTED_BN3D_COUNT,
        "input_resolution_hw": [240, 320],
        "first_conv_received_shape": first_conv_shape,
        "normalization_mean": list(aug_r2p1d.MEAN_R2PLUS1D),
        "normalization_std": list(aug_r2p1d.STD_R2PLUS1D),
        "train_label_smoothing": ft.TRAIN_LABEL_SMOOTHING,
        "val_label_smoothing": ft.VAL_LABEL_SMOOTHING,
        "real_clip_decode_and_draw_parity_passed": True,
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
        "test_rejection_passed": test_rejected,
        "test_video_opens": 0,
    }
    out_path = Path(ft.VERIFY_REPORT)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
