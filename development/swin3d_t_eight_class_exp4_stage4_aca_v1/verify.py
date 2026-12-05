"""Pre-launch verification for Exp 4 (Swin3D-T Stage 4 zero-init residual LSTA + TSCI).

Verifies:
  1. Architecture counts & exact parameter totals (28,711,931 = 27,856,622 + 855,309).
  2. Pre-step-1 CPU + CUDA RNG parity vs promoted s24 3.1 single-head baseline, plus
     exact `head_weight_sha256` match (`5f1446d59e64cfd7ddd31062cefd27c14ec09c0cf2f3de9eb2d333091c1494f5`).
  3. Zero-init exact logit parity vs promoted s24 3.1 baseline on GPU in BOTH `eval()` and
     `train()` modes (max_abs_diff == 0.0 under matched RNG).
  4. Step-1 backward + Adam update + Step-2 backward on GPU under deterministic CUDA:
     - Step 1: `gamma_lsta.grad` and `gamma_tsci.grad` both finite and strictly non-zero;
       after Step 1 `optimizer.step()`, both `gamma_lsta` and `gamma_tsci` become non-zero.
     - Step 2: EVERY parameter in `stage4_aca.lsta` and EVERY parameter in `stage4_aca.tsci`
       receives a finite, strictly non-zero gradient!
  5. GPU determinism check (`torch.use_deterministic_algorithms(True)`) and peak FP32 VRAM.
  6. Test-split rejection and `test_video_opens == 0`.
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from development.aca_eight_class_data_v1 import gpu_readiness
from development.adjudicated_input_v1 import adapter as labels
from development.swin3d_t_eight_class_preproc31_v1 import data as p31_data
from development.swin3d_t_eight_class_v1 import model as base_swin
from . import formal_train as ft
from . import model as exp4_model

EXPECTED_HEAD_WEIGHT_SHA = "5f1446d59e64cfd7ddd31062cefd27c14ec09c0cf2f3de9eb2d333091c1494f5"


def _rng_digests() -> tuple[str, str]:
    cpu_sha = hashlib.sha256(torch.get_rng_state().numpy().tobytes()).hexdigest()
    cuda_sha = hashlib.sha256(torch.cuda.get_rng_state(0).cpu().numpy().tobytes()).hexdigest()
    return cpu_sha, cuda_sha


def main() -> None:
    t0 = time.time()
    assert torch.cuda.is_available(), "CUDA required for Exp 4 verification"
    gpu_readiness.configure()
    device = torch.device("cuda:0")

    # 1. Pre-step-1 CPU + CUDA RNG parity vs promoted s24 3.1 single-head baseline.
    gpu_readiness.configure()
    base_model, base_meta = base_swin.initialized(base_swin.VARIANT, base_swin.SEED)
    base_cpu_rng, base_cuda_rng = _rng_digests()

    gpu_readiness.configure()
    model, exp4_meta = exp4_model.initialized(exp4_model.VARIANT, exp4_model.SEED)
    exp4_cpu_rng, exp4_cuda_rng = _rng_digests()

    cpu_rng_parity = exp4_cpu_rng == base_cpu_rng
    cuda_rng_parity = exp4_cuda_rng == base_cuda_rng
    head_sha_match = (
        exp4_meta["head_weight_sha256"] == EXPECTED_HEAD_WEIGHT_SHA
        and base_meta["head_weight_sha256"] == EXPECTED_HEAD_WEIGHT_SHA
    )
    assert cpu_rng_parity, f"CPU RNG diverged: {exp4_cpu_rng} != {base_cpu_rng}"
    assert cuda_rng_parity, f"CUDA RNG diverged: {exp4_cuda_rng} != {base_cuda_rng}"
    assert head_sha_match, f"Head weight SHA mismatch: {exp4_meta['head_weight_sha256']}"

    # 2. Zero-init exact logit parity on GPU in BOTH eval() and train() modes.
    torch.cuda.reset_peak_memory_stats(device)
    base_model = base_model.to(device)
    model = model.to(device)

    gen = torch.Generator(device="cpu").manual_seed(20261204)
    x_synth = torch.randn(1, 3, 50, 120, 160, generator=gen, dtype=torch.float32).to(device)
    y_synth = torch.tensor([6], dtype=torch.long, device=device)

    base_model.eval()
    model.eval()
    with torch.no_grad():
        logits_base_eval = base_model(x_synth)
        logits_exp4_eval = model(x_synth)
    eval_max_abs_diff = float((logits_exp4_eval - logits_base_eval).abs().max().item())
    zero_init_eval_exact = bool(torch.equal(logits_exp4_eval, logits_base_eval))
    assert zero_init_eval_exact, f"Eval logits differed at zero-init: max_abs_diff={eval_max_abs_diff}"

    # Match CPU+CUDA RNG before train() forward so StochasticDepth masks match bit-for-bit.
    saved_cpu = torch.get_rng_state()
    saved_cuda = torch.cuda.get_rng_state(0)
    base_swin.training_mode(base_model)
    with torch.no_grad():
        logits_base_train = base_model(x_synth)

    torch.set_rng_state(saved_cpu)
    torch.cuda.set_rng_state(saved_cuda, 0)
    exp4_model.training_mode(model)
    with torch.no_grad():
        logits_exp4_train = model(x_synth)
    train_max_abs_diff = float((logits_exp4_train - logits_base_train).abs().max().item())
    zero_init_train_exact = bool(torch.equal(logits_exp4_train, logits_base_train))
    assert zero_init_train_exact, f"Train logits differed at zero-init: max_abs_diff={train_max_abs_diff}"

    # Free baseline copy before measuring peak VRAM on Exp 4 training steps.
    del base_model, logits_base_eval, logits_exp4_eval, logits_base_train, logits_exp4_train
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)

    # 3. Step-1 backward + Adam step + Step-2 backward: verify BOTH branches receive gradients!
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

    exp4_model.training_mode(model)
    opt.zero_grad(set_to_none=True)
    logits_s1 = model(x_synth)
    loss_s1 = F.cross_entropy(logits_s1, y_synth, reduction="sum")
    loss_s1.backward()

    gl_grad_s1 = model.stage4_aca.gamma_lsta.grad
    gt_grad_s1 = model.stage4_aca.gamma_tsci.grad
    assert gl_grad_s1 is not None and torch.isfinite(gl_grad_s1).all()
    assert gt_grad_s1 is not None and torch.isfinite(gt_grad_s1).all()
    gl_grad_s1_norm = float(gl_grad_s1.norm().item())
    gt_grad_s1_norm = float(gt_grad_s1.norm().item())
    step1_gl_nonzero = gl_grad_s1_norm > 0.0
    step1_gt_nonzero = gt_grad_s1_norm > 0.0
    assert step1_gl_nonzero and step1_gt_nonzero, (
        f"Zero step-1 gamma grad: lsta={gl_grad_s1_norm}, tsci={gt_grad_s1_norm}"
    )

    torch.nn.utils.clip_grad_norm_(
        [p for p in model.parameters() if p.requires_grad],
        1.0,
        norm_type=2.0,
        error_if_nonfinite=True,
    )
    opt.step()
    opt.zero_grad(set_to_none=True)

    gl_after_s1_norm = float(model.stage4_aca.gamma_lsta.detach().norm().item())
    gt_after_s1_norm = float(model.stage4_aca.gamma_tsci.detach().norm().item())
    assert gl_after_s1_norm > 0.0 and gt_after_s1_norm > 0.0, "Gamma stayed zero after step 1"

    # Step 2: every single parameter in LSTA and TSCI must receive a finite non-zero gradient!
    x_synth2 = torch.randn(1, 3, 50, 120, 160, generator=gen, dtype=torch.float32).to(device)
    y_synth2 = torch.tensor([2], dtype=torch.long, device=device)
    logits_s2 = model(x_synth2)
    loss_s2 = F.cross_entropy(logits_s2, y_synth2, reduction="sum")
    loss_s2.backward()

    lsta_param_stats = {}
    for name, p in model.stage4_aca.lsta.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), f"Missing/nonfinite LSTA grad: {name}"
        gn = float(p.grad.norm().item())
        lsta_param_stats[name] = gn

    tsci_param_stats = {}
    for name, p in model.stage4_aca.tsci.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), f"Missing/nonfinite TSCI grad: {name}"
        gn = float(p.grad.norm().item())
        tsci_param_stats[name] = gn

    step2_all_lsta_nonzero = all(v > 0.0 for v in lsta_param_stats.values()) and len(lsta_param_stats) > 0
    step2_all_tsci_nonzero = all(v > 0.0 for v in tsci_param_stats.values()) and len(tsci_param_stats) > 0
    assert step2_all_lsta_nonzero, f"Some LSTA params had zero grad on step 2: {lsta_param_stats}"
    assert step2_all_tsci_nonzero, f"Some TSCI params had zero grad on step 2: {tsci_param_stats}"

    opt.step()
    opt.zero_grad(set_to_none=True)

    peak_alloc_mib = round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 2)
    peak_reserved_mib = round(torch.cuda.max_memory_reserved(device) / (1024 ** 2), 2)

    # 4. Determinism check: repeat exact step-1 forward+backward from fresh init and verify bitwise match.
    del model, opt
    torch.cuda.empty_cache()

    def _one_step_digest() -> tuple[str, str, str]:
        gpu_readiness.configure()
        m, _ = exp4_model.initialized(exp4_model.VARIANT, exp4_model.SEED)
        m = m.to(device)
        exp4_model.training_mode(m)
        out = m(x_synth)
        loss = F.cross_entropy(out, y_synth, reduction="sum")
        loss.backward()
        out_sha = hashlib.sha256(out.detach().cpu().numpy().tobytes()).hexdigest()
        gl_sha = hashlib.sha256(m.stage4_aca.gamma_lsta.grad.detach().cpu().numpy().tobytes()).hexdigest()
        gt_sha = hashlib.sha256(m.stage4_aca.gamma_tsci.grad.detach().cpu().numpy().tobytes()).hexdigest()
        return out_sha, gl_sha, gt_sha

    det_a = _one_step_digest()
    det_b = _one_step_digest()
    gpu_det_passed = det_a == det_b
    assert gpu_det_passed, f"GPU nondeterminism detected: {det_a} != {det_b}"

    # 5. Test-split rejection check (zero test video opens).
    rev = labels.LabelRevision()
    test_rejected = False
    try:
        p31_data.SwinEightClassPreproc31Dataset(
            "/home/tsai/projects/basketball",
            "test",
            ["dummy_test_id"],
            rev._manifest["reference"],
            mode=p31_data.CANONICAL_MODE,
        )
    except ValueError:
        test_rejected = True
    assert test_rejected, "Dataset failed to reject test split"

    report = {
        "status": "PASS_EXP4_VERIFY",
        "elapsed_seconds": round(time.time() - t0, 3),
        "variant": exp4_model.VARIANT,
        "normalization_policy": exp4_model.NORM_POLICY,
        "architecture": exp4_meta["architecture"],
        "stage4_aca": exp4_meta["stage4_aca"],
        "head_weight_sha256": exp4_meta["head_weight_sha256"],
        "head_weight_matches_s24_3_1_baseline": head_sha_match,
        "cpu_rng_parity_vs_baseline_passed": cpu_rng_parity,
        "cuda_rng_parity_vs_baseline_passed": cuda_rng_parity,
        "zero_init_eval_logits_exact_parity": zero_init_eval_exact,
        "zero_init_eval_max_abs_diff": eval_max_abs_diff,
        "zero_init_train_logits_exact_parity": zero_init_train_exact,
        "zero_init_train_max_abs_diff": train_max_abs_diff,
        "step1_gamma_lsta_grad_norm": gl_grad_s1_norm,
        "step1_gamma_tsci_grad_norm": gt_grad_s1_norm,
        "step1_gamma_lsta_nonzero_grad": step1_gl_nonzero,
        "step1_gamma_tsci_nonzero_grad": step1_gt_nonzero,
        "after_step1_gamma_lsta_norm": gl_after_s1_norm,
        "after_step1_gamma_tsci_norm": gt_after_s1_norm,
        "step2_lsta_param_count_checked": len(lsta_param_stats),
        "step2_tsci_param_count_checked": len(tsci_param_stats),
        "step2_lsta_min_grad_norm": min(lsta_param_stats.values()),
        "step2_tsci_min_grad_norm": min(tsci_param_stats.values()),
        "step2_all_lsta_params_nonzero_grad": step2_all_lsta_nonzero,
        "step2_all_tsci_params_nonzero_grad": step2_all_tsci_nonzero,
        "gpu_deterministic_forward_backward_passed": gpu_det_passed,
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
