"""Pre-launch verification for Exp 6A (Zero-Init Gated Temporal Attention on promoted Exp 5C)."""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import torch

from development.aca_eight_class_data_v1 import gpu_readiness
from development.adjudicated_input_v1 import adapter as labels
from development.swin3d_t_eight_class_exp5a2_224_ls005_v1 import formal_train as ls_helper
from development.swin3d_t_eight_class_exp5c_native240x320_v1 import data as exp5c_data
from development.swin3d_t_eight_class_exp5c_native240x320_v1 import model as exp5c_model
from . import formal_train as ft
from . import model as exp6a_model


def _rng_digests() -> tuple[str, str]:
    cpu_sha = hashlib.sha256(torch.get_rng_state().numpy().tobytes()).hexdigest()
    cuda_sha = hashlib.sha256(torch.cuda.get_rng_state(0).cpu().numpy().tobytes()).hexdigest()
    return cpu_sha, cuda_sha


def main() -> None:
    t0 = time.time()
    assert torch.cuda.is_available(), "CUDA required"
    device = torch.device("cuda:0")

    # 1. Pre-step-1 CPU + CUDA RNG parity & head_weight_sha256 vs promoted Exp 5C s24 champion.
    gpu_readiness.configure()
    base_model, base_meta = exp5c_model.initialized(exp5c_model.VARIANT, exp5c_model.SEED)
    base_cpu_rng, base_cuda_rng = _rng_digests()

    gpu_readiness.configure()
    model, cur_meta = exp6a_model.initialized(exp6a_model.VARIANT, exp6a_model.SEED)
    cur_cpu_rng, cur_cuda_rng = _rng_digests()

    cpu_rng_parity = cur_cpu_rng == base_cpu_rng
    cuda_rng_parity = cur_cuda_rng == base_cuda_rng
    head_sha_match = cur_meta["head_weight_sha256"] == base_meta["head_weight_sha256"]
    assert cpu_rng_parity and cuda_rng_parity and head_sha_match

    # 2. Step-0 forward equivalence vs Exp 5C + exact uniform alpha=1/25 + full (8,7,7) windows.
    gen = torch.Generator(device="cpu").manual_seed(20261207)
    x_synth = torch.randn(1, 3, 50, 240, 320, generator=gen, dtype=torch.float32).to(device)
    y_synth = torch.tensor([6], dtype=torch.long, device=device)

    base_model = base_model.to(device).eval()
    model = model.to(device).eval()
    with torch.no_grad():
        out_base = base_model(x_synth)
        out_6a, alpha = model.forward_with_attention(x_synth)
    max_diff = float((out_base - out_6a).abs().max().item())
    alpha_max_err = float((alpha - (1.0 / 25.0)).abs().max().item())
    geoms = model.collect_last_runtime_geometries()
    all_full_877 = len(geoms) == 12 and all(
        g["geometry"]["actual_window_size"] == [8, 7, 7] and g["geometry"]["window_clipped"] is False
        for g in geoms
    )
    assert max_diff < 1e-5, f"Step-0 forward mismatch vs Exp 5C: {max_diff}"
    assert alpha_max_err < 1e-6, f"Step-0 alpha not uniform 1/25: {alpha_max_err}"
    assert all_full_877

    del base_model, model
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)

    # 3. Bitwise GPU deterministic LS=0.05 step + non-zero gradient into temporal_attn.w.weight.
    def _one_ls_step():
        gpu_readiness.configure()
        m, _ = exp6a_model.initialized(exp6a_model.VARIANT, exp6a_model.SEED)
        m = m.to(device)
        exp6a_model.training_mode(m)
        out = m(x_synth)
        loss = ls_helper.summed_ce_label_smoothed(out, y_synth, eps=ft.TRAIN_LABEL_SMOOTHING)
        loss.backward()
        w_grad_norm = float(m.temporal_attn.w.weight.grad.detach().norm().item())
        return (
            hashlib.sha256(out.detach().cpu().numpy().tobytes()).hexdigest(),
            hashlib.sha256(m.head.weight.grad.detach().cpu().numpy().tobytes()).hexdigest(),
            hashlib.sha256(m.temporal_attn.w.weight.grad.detach().cpu().numpy().tobytes()).hexdigest(),
            w_grad_norm,
        )

    det_a = _one_ls_step()
    det_b = _one_ls_step()
    gpu_det = det_a[:3] == det_b[:3]
    w_grad_nonzero = det_a[3] > 0.0
    assert gpu_det, "GPU nondeterminism detected in Exp 6A"
    assert w_grad_nonzero, "Zero gradient into temporal_attn.w.weight"
    peak_alloc_mib = round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 2)
    peak_reserved_mib = round(torch.cuda.max_memory_reserved(device) / (1024 ** 2), 2)

    # 4. Test-split rejection (zero test video opens).
    base_plan = ft._base_plan()
    rev = labels.LabelRevision()
    test_rejected = False
    try:
        exp5c_data.SwinEightClassPreproc31Native240x320Dataset(
            base_plan["source_root"], "test", ["dummy_test_id"], rev._manifest["reference"]
        )
    except ValueError:
        test_rejected = True
    assert test_rejected

    report = {
        "status": "PASS_EXP6A_VERIFY",
        "elapsed_seconds": round(time.time() - t0, 3),
        "variant": exp6a_model.VARIANT,
        "input_resolution_hw": [240, 320],
        "train_label_smoothing": ft.TRAIN_LABEL_SMOOTHING,
        "val_label_smoothing": ft.VAL_LABEL_SMOOTHING,
        "total_params": exp6a_model.EXPECTED_TOTAL_PARAMS,
        "added_temporal_attn_params": exp6a_model.EXPECTED_NEW_ATTN_PARAMS,
        "head_weight_sha256": cur_meta["head_weight_sha256"],
        "head_weight_matches_exp5c_champion": head_sha_match,
        "temporal_attn_state_sha256": cur_meta["temporal_attn_state_sha256"],
        "cpu_rng_parity_vs_exp5c_passed": cpu_rng_parity,
        "cuda_rng_parity_vs_exp5c_passed": cuda_rng_parity,
        "step0_forward_max_abs_diff_vs_exp5c": max_diff,
        "step0_forward_equiv_vs_exp5c_passed": True,
        "step0_alpha_uniform_max_err": alpha_max_err,
        "step0_alpha_uniform_1_over_25_passed": True,
        "temporal_attn_w_grad_norm_step1": det_a[3],
        "temporal_attn_grad_nonzero_passed": w_grad_nonzero,
        "all_12_blocks_full_8x7x7_no_clipping": all_full_877,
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
