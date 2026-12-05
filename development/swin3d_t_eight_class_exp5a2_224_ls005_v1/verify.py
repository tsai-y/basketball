"""Pre-launch verification for Exp 5A-2A (224x224 + Section 3.1 + Label Smoothing eps=0.05)."""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from development.aca_eight_class_data_v1 import gpu_readiness, loop_core
from development.adjudicated_input_v1 import adapter as labels
from development.swin3d_t_eight_class_exp5a_224_v1 import data as exp5a_data
from development.swin3d_t_eight_class_exp5a_224_v1 import model as exp5a_model
from development.swin3d_t_eight_class_v1 import model as base_swin
from . import formal_train as ft

EXPECTED_HEAD_WEIGHT_SHA = "5f1446d59e64cfd7ddd31062cefd27c14ec09c0cf2f3de9eb2d333091c1494f5"


def _rng_digests() -> tuple[str, str]:
    cpu_sha = hashlib.sha256(torch.get_rng_state().numpy().tobytes()).hexdigest()
    cuda_sha = hashlib.sha256(torch.cuda.get_rng_state(0).cpu().numpy().tobytes()).hexdigest()
    return cpu_sha, cuda_sha


def main() -> None:
    t0 = time.time()
    assert torch.cuda.is_available(), "CUDA required"
    device = torch.device("cuda:0")

    # 1. Formula parity for LS=0.05 vs explicit smoothed target + unsmoothed val parity.
    gen = torch.Generator(device="cpu").manual_seed(20261205)
    logits_cpu = torch.randn(4, 8, generator=gen, dtype=torch.float32)
    targets_cpu = torch.tensor([0, 3, 6, 7], dtype=torch.long)
    ls_loss = ft.summed_ce_label_smoothed(logits_cpu, targets_cpu, eps=ft.TRAIN_LABEL_SMOOTHING)
    log_p = F.log_softmax(logits_cpu.double(), dim=1)
    q = torch.full((4, 8), ft.TRAIN_LABEL_SMOOTHING / 8.0, dtype=torch.float64)
    q[torch.arange(4), targets_cpu] += 1.0 - ft.TRAIN_LABEL_SMOOTHING
    manual_ls = float(-(q * log_p).sum().item())
    ls_diff = abs(float(ls_loss.item()) - manual_ls)
    assert ls_diff < 1e-6, f"LS=0.05 formula mismatch: {ls_diff}"

    val_ce_loop = float(loop_core.summed_ce(logits_cpu, targets_cpu).item())
    val_ce_ref = float(F.cross_entropy(logits_cpu.double(), targets_cpu, reduction="sum", label_smoothing=0.0).item())
    val_diff = abs(val_ce_loop - val_ce_ref)
    assert val_diff < 1e-6, f"Unsmoothed val CE mismatch: {val_diff}"

    # 2. Pre-step-1 CPU + CUDA RNG parity & head_weight_sha256 vs champion s24 3.1.
    gpu_readiness.configure()
    _, base_meta = base_swin.initialized(base_swin.VARIANT, base_swin.SEED)
    base_cpu_rng, base_cuda_rng = _rng_digests()

    gpu_readiness.configure()
    model, exp5a_meta = exp5a_model.initialized(exp5a_model.VARIANT, exp5a_model.SEED)
    cur_cpu_rng, cur_cuda_rng = _rng_digests()

    cpu_rng_parity = cur_cpu_rng == base_cpu_rng
    cuda_rng_parity = cur_cuda_rng == base_cuda_rng
    head_sha_match = (
        exp5a_meta["head_weight_sha256"] == EXPECTED_HEAD_WEIGHT_SHA
        and base_meta["head_weight_sha256"] == EXPECTED_HEAD_WEIGHT_SHA
    )
    assert cpu_rng_parity and cuda_rng_parity and head_sha_match

    # 3. Full (8, 7, 7) window check + deterministic GPU LS=0.05 step + peak VRAM.
    model = model.to(device)
    x_synth = torch.randn(1, 3, 50, 224, 224, generator=gen, dtype=torch.float32).to(device)
    y_synth = torch.tensor([6], dtype=torch.long, device=device)
    model.eval()
    with torch.no_grad():
        _ = model(x_synth)
    geoms = model.collect_last_runtime_geometries()
    all_full_877 = len(geoms) == 12 and all(
        g["geometry"]["actual_window_size"] == [8, 7, 7] and g["geometry"]["window_clipped"] is False
        for g in geoms
    )
    assert all_full_877

    torch.cuda.reset_peak_memory_stats(device)
    def _one_ls_step():
        gpu_readiness.configure()
        m, _ = exp5a_model.initialized(exp5a_model.VARIANT, exp5a_model.SEED)
        m = m.to(device)
        exp5a_model.training_mode(m)
        out = m(x_synth)
        loss = ft.summed_ce_label_smoothed(out, y_synth, eps=ft.TRAIN_LABEL_SMOOTHING)
        loss.backward()
        return (
            hashlib.sha256(out.detach().cpu().numpy().tobytes()).hexdigest(),
            hashlib.sha256(m.head.weight.grad.detach().cpu().numpy().tobytes()).hexdigest(),
        )

    del model
    torch.cuda.empty_cache()
    det_a = _one_ls_step()
    det_b = _one_ls_step()
    gpu_det = det_a == det_b
    assert gpu_det, "GPU nondeterminism detected"
    peak_alloc_mib = round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 2)
    peak_reserved_mib = round(torch.cuda.max_memory_reserved(device) / (1024 ** 2), 2)

    # 4. Test-split rejection (zero test video opens).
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
        "status": "PASS_EXP5A2_VERIFY",
        "elapsed_seconds": round(time.time() - t0, 3),
        "variant": exp5a_model.VARIANT,
        "input_resolution_hw": [224, 224],
        "train_label_smoothing": ft.TRAIN_LABEL_SMOOTHING,
        "val_label_smoothing": ft.VAL_LABEL_SMOOTHING,
        "ls_formula_abs_diff": ls_diff,
        "ls_formula_parity_passed": True,
        "val_unsmoothed_abs_diff": val_diff,
        "val_strictly_unsmoothed_passed": True,
        "head_weight_sha256": exp5a_meta["head_weight_sha256"],
        "head_weight_matches_s24_3_1_baseline": head_sha_match,
        "cpu_rng_parity_vs_baseline_passed": cpu_rng_parity,
        "cuda_rng_parity_vs_baseline_passed": cuda_rng_parity,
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
