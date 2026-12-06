"""Pre-launch verification for Exp 5B (Spatial 2x2 grid residual head on promoted 224+3.1+LS0.05 champion)."""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import torch

from development.aca_eight_class_data_v1 import gpu_readiness
from development.adjudicated_input_v1 import adapter as labels
from development.swin3d_t_eight_class_exp5a2_224_ls005_v1 import formal_train as champ_ft
from development.swin3d_t_eight_class_exp5a_224_v1 import data as exp5a_data
from development.swin3d_t_eight_class_exp5a_224_v1 import model as base_224
from . import formal_train as ft
from . import model as exp5b_model

EXPECTED_HEAD_WEIGHT_SHA = "5f1446d59e64cfd7ddd31062cefd27c14ec09c0cf2f3de9eb2d333091c1494f5"


def _rng_digests() -> tuple[str, str]:
    cpu_sha = hashlib.sha256(torch.get_rng_state().numpy().tobytes()).hexdigest()
    cuda_sha = hashlib.sha256(torch.cuda.get_rng_state(0).cpu().numpy().tobytes()).hexdigest()
    return cpu_sha, cuda_sha


def main() -> None:
    t0 = time.time()
    assert torch.cuda.is_available(), "CUDA required"
    device = torch.device("cuda:0")

    # 1. Pre-step-1 CPU + CUDA RNG parity & head_weight_sha256 vs promoted s24 champion.
    gpu_readiness.configure()
    base_model, base_meta = base_224.initialized(base_224.VARIANT, base_224.SEED)
    base_cpu_rng, base_cuda_rng = _rng_digests()

    gpu_readiness.configure()
    model, exp5b_meta = exp5b_model.initialized(exp5b_model.VARIANT, exp5b_model.SEED)
    cur_cpu_rng, cur_cuda_rng = _rng_digests()

    cpu_rng_parity = cur_cpu_rng == base_cpu_rng
    cuda_rng_parity = cur_cuda_rng == base_cuda_rng
    head_sha_match = (
        exp5b_meta["head_weight_sha256"] == EXPECTED_HEAD_WEIGHT_SHA
        and base_meta["head_weight_sha256"] == EXPECTED_HEAD_WEIGHT_SHA
    )
    assert cpu_rng_parity and cuda_rng_parity and head_sha_match

    # 2. Zero-init exact logit parity in BOTH eval() and train() (matched RNG), + full (8,7,7) windows.
    base_model = base_model.to(device)
    model = model.to(device)
    gen = torch.Generator(device="cpu").manual_seed(20261206)
    x_synth = torch.randn(1, 3, 50, 224, 224, generator=gen, dtype=torch.float32).to(device)
    y_synth = torch.tensor([6], dtype=torch.long, device=device)

    base_model.eval()
    model.eval()
    with torch.no_grad():
        out_base_eval = base_model(x_synth)
        out_exp5b_eval = model(x_synth)
    eval_exact = bool(torch.equal(out_exp5b_eval, out_base_eval))
    eval_diff = float((out_exp5b_eval - out_base_eval).abs().max().item())
    assert eval_exact, f"Eval logits differed at zero-init: {eval_diff}"

    geoms = model.collect_last_runtime_geometries()
    all_full_877 = len(geoms) == 12 and all(
        g["geometry"]["actual_window_size"] == [8, 7, 7] and g["geometry"]["window_clipped"] is False
        for g in geoms
    )
    assert all_full_877

    saved_cpu, saved_cuda = torch.get_rng_state(), torch.cuda.get_rng_state(0)
    base_224.training_mode(base_model)
    with torch.no_grad():
        out_base_train = base_model(x_synth)
    torch.set_rng_state(saved_cpu)
    torch.cuda.set_rng_state(saved_cuda, 0)
    exp5b_model.training_mode(model)
    with torch.no_grad():
        out_exp5b_train = model(x_synth)
    train_exact = bool(torch.equal(out_exp5b_train, out_base_train))
    train_diff = float((out_exp5b_train - out_base_train).abs().max().item())
    assert train_exact, f"Train logits differed at zero-init: {train_diff}"

    del base_model, out_base_eval, out_exp5b_eval, out_base_train, out_exp5b_train
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)

    # 3. Step 1 & Step 2 gradient flow verification (LS=0.05 backward).
    opt = torch.optim.Adam(
        [p for p in model.parameters() if p.requires_grad],
        lr=1e-4, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0, amsgrad=False, foreach=False, fused=False,
    )
    exp5b_model.training_mode(model)
    opt.zero_grad(set_to_none=True)
    out1 = model(x_synth)
    loss1 = champ_ft.summed_ce_label_smoothed(out1, y_synth, eps=ft.TRAIN_LABEL_SMOOTHING)
    loss1.backward()
    s1_head_grad = float(model.spatial_head.weight.grad.norm().item())
    assert s1_head_grad > 0.0 and torch.isfinite(model.spatial_head.weight.grad).all()
    opt.step()
    opt.zero_grad(set_to_none=True)
    s1_head_weight_norm = float(model.spatial_head.weight.detach().norm().item())
    assert s1_head_weight_norm > 0.0

    x_synth2 = torch.randn(1, 3, 50, 224, 224, generator=gen, dtype=torch.float32).to(device)
    y_synth2 = torch.tensor([2], dtype=torch.long, device=device)
    out2 = model(x_synth2)
    loss2 = champ_ft.summed_ce_label_smoothed(out2, y_synth2, eps=ft.TRAIN_LABEL_SMOOTHING)
    loss2.backward()
    s2_norm_w_grad = float(model.spatial_norm.weight.grad.norm().item())
    s2_norm_b_grad = float(model.spatial_norm.bias.grad.norm().item())
    assert s2_norm_w_grad > 0.0 and s2_norm_b_grad > 0.0
    opt.step()
    opt.zero_grad(set_to_none=True)

    peak_alloc_mib = round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 2)
    peak_reserved_mib = round(torch.cuda.max_memory_reserved(device) / (1024 ** 2), 2)
    del model, opt
    torch.cuda.empty_cache()

    # 4. Determinism check.
    def _one_step():
        gpu_readiness.configure()
        m, _ = exp5b_model.initialized(exp5b_model.VARIANT, exp5b_model.SEED)
        m = m.to(device)
        exp5b_model.training_mode(m)
        o = m(x_synth)
        l = champ_ft.summed_ce_label_smoothed(o, y_synth, eps=ft.TRAIN_LABEL_SMOOTHING)
        l.backward()
        return (
            hashlib.sha256(o.detach().cpu().numpy().tobytes()).hexdigest(),
            hashlib.sha256(m.spatial_head.weight.grad.detach().cpu().numpy().tobytes()).hexdigest(),
        )

    gpu_det = _one_step() == _one_step()
    assert gpu_det

    # 5. Test-split rejection.
    rev = labels.LabelRevision()
    test_rejected = False
    try:
        exp5a_data.SwinEightClassPreproc31Res224Dataset(
            "/home/tsai/projects/basketball", "test", ["dummy_test_id"], rev._manifest["reference"]
        )
    except ValueError:
        test_rejected = True
    assert test_rejected

    report = {
        "status": "PASS_EXP5B_VERIFY",
        "elapsed_seconds": round(time.time() - t0, 3),
        "variant": exp5b_model.VARIANT,
        "architecture": exp5b_meta["architecture"],
        "spatial_pool_head": exp5b_meta["spatial_pool_head"],
        "head_weight_sha256": exp5b_meta["head_weight_sha256"],
        "head_weight_matches_s24_champion": head_sha_match,
        "cpu_rng_parity_vs_champion_passed": cpu_rng_parity,
        "cuda_rng_parity_vs_champion_passed": cuda_rng_parity,
        "zero_init_eval_logits_exact_parity": eval_exact,
        "zero_init_eval_max_abs_diff": eval_diff,
        "zero_init_train_logits_exact_parity": train_exact,
        "zero_init_train_max_abs_diff": train_diff,
        "all_12_blocks_full_8x7x7_no_clipping": all_full_877,
        "step1_spatial_head_grad_norm": s1_head_grad,
        "step1_spatial_head_nonzero_grad": s1_head_grad > 0.0,
        "after_step1_spatial_head_weight_norm": s1_head_weight_norm,
        "step2_spatial_norm_weight_grad_norm": s2_norm_w_grad,
        "step2_spatial_norm_bias_grad_norm": s2_norm_b_grad,
        "step2_spatial_norm_nonzero_grad": s2_norm_w_grad > 0.0 and s2_norm_b_grad > 0.0,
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
