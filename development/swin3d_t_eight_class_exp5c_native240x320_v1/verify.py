"""Pre-launch verification for Exp 5C (native 240x320 + Section 3.1 + Label Smoothing eps=0.05)."""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from development.aca_eight_class_data_v1 import gpu_readiness, loop_core
from development.adjudicated_input_v1 import adapter as labels
from development.swin3d_t_binary50_spatial_224_v1 import augment as aug224
from development.swin3d_t_eight_class_exp5a2_224_ls005_v1 import formal_train as parent_champ
from development.swin3d_t_eight_class_exp5a_224_v1 import model as exp5a_model
from . import augment as aug240
from . import data as exp5c_data
from . import formal_train as ft
from . import model as exp5c_model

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
    gen = torch.Generator(device="cpu").manual_seed(20261206)
    logits_cpu = torch.randn(4, 8, generator=gen, dtype=torch.float32)
    targets_cpu = torch.tensor([0, 3, 6, 7], dtype=torch.long)
    ls_loss = parent_champ.summed_ce_label_smoothed(logits_cpu, targets_cpu, eps=ft.TRAIN_LABEL_SMOOTHING)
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

    # 2. Pre-step-1 CPU + CUDA RNG parity & head_weight_sha256 vs promoted s24 Exp 5A-2A champion.
    gpu_readiness.configure()
    _, champ_meta = exp5a_model.initialized(exp5a_model.VARIANT, exp5a_model.SEED)
    champ_cpu_rng, champ_cuda_rng = _rng_digests()

    gpu_readiness.configure()
    model, exp5c_meta = exp5c_model.initialized(exp5c_model.VARIANT, exp5c_model.SEED)
    cur_cpu_rng, cur_cuda_rng = _rng_digests()

    cpu_rng_parity = cur_cpu_rng == champ_cpu_rng
    cuda_rng_parity = cur_cuda_rng == champ_cuda_rng
    head_sha_match = (
        exp5c_meta["head_weight_sha256"] == EXPECTED_HEAD_WEIGHT_SHA
        and champ_meta["head_weight_sha256"] == EXPECTED_HEAD_WEIGHT_SHA
    )
    assert cpu_rng_parity and cuda_rng_parity and head_sha_match

    # 3. Full (8, 7, 7) window check at native 240x320 (Stage 1..4 = 60x80, 30x40, 15x20, 8x10).
    model = model.to(device)
    x_synth = torch.randn(1, 3, 50, 240, 320, generator=gen, dtype=torch.float32).to(device)
    y_synth = torch.tensor([6], dtype=torch.long, device=device)
    model.eval()
    with torch.no_grad():
        _ = model(x_synth)
    geoms = model.collect_last_runtime_geometries()
    all_full_877 = len(geoms) == 12 and all(
        g["geometry"]["actual_window_size"] == [8, 7, 7] and g["geometry"]["window_clipped"] is False
        for g in geoms
    )
    assert all_full_877, f"Unexpected window clipping at 240x320: {geoms}"

    # 4. Real 1-clip train & 1-clip validation decode + spatial draw parity vs aug224.
    base_plan = ft._base_plan()
    rev = labels.LabelRevision()
    tr_id = base_plan["train_ids"][0]
    va_id = base_plan["validation_ids"][0]
    tr_ds = exp5c_data.SwinEightClassPreproc31Native240x320Dataset(
        base_plan["source_root"], "train", [tr_id], rev._manifest["reference"]
    )
    tr_ds.set_epoch(0)
    tr_item = tr_ds[0]
    va_ds = exp5c_data.SwinEightClassPreproc31Native240x320Dataset(
        base_plan["source_root"], "validation", [va_id], rev._manifest["reference"]
    )
    va_item = va_ds[0]
    collator = exp5c_data.SwinEightClassPreproc31Native240x320Collator()
    tr_batch = collator([tr_item])
    va_batch = collator([va_item])
    draw_parity = aug240.parameters(exp5c_model.SEED, 0, tr_id) == aug224.parameters(exp5c_model.SEED, 0, tr_id)
    assert (
        tuple(tr_batch["tensor"].shape) == (1, 3, 50, 240, 320)
        and tuple(va_batch["tensor"].shape) == (1, 3, 50, 240, 320)
        and tr_item["metadata"]["resize_interpolation"] == "none_native_240x320"
        and va_item["metadata"]["resize_interpolation"] == "none_native_240x320"
        and draw_parity
    )

    # 5. Bitwise GPU deterministic LS=0.05 step + peak VRAM at 240x320.
    del model
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)

    def _one_ls_step():
        gpu_readiness.configure()
        m, _ = exp5c_model.initialized(exp5c_model.VARIANT, exp5c_model.SEED)
        m = m.to(device)
        exp5c_model.training_mode(m)
        out = m(x_synth)
        loss = parent_champ.summed_ce_label_smoothed(out, y_synth, eps=ft.TRAIN_LABEL_SMOOTHING)
        loss.backward()
        return (
            hashlib.sha256(out.detach().cpu().numpy().tobytes()).hexdigest(),
            hashlib.sha256(m.head.weight.grad.detach().cpu().numpy().tobytes()).hexdigest(),
        )

    det_a = _one_ls_step()
    det_b = _one_ls_step()
    gpu_det = det_a == det_b
    assert gpu_det, "GPU nondeterminism detected at 240x320"
    peak_alloc_mib = round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 2)
    peak_reserved_mib = round(torch.cuda.max_memory_reserved(device) / (1024 ** 2), 2)

    # 6. Test-split rejection (zero test video opens).
    test_rejected = False
    try:
        exp5c_data.SwinEightClassPreproc31Native240x320Dataset(
            base_plan["source_root"], "test", ["dummy_test_id"], rev._manifest["reference"]
        )
    except ValueError:
        test_rejected = True
    assert test_rejected

    report = {
        "status": "PASS_EXP5C_VERIFY",
        "elapsed_seconds": round(time.time() - t0, 3),
        "variant": exp5c_model.VARIANT,
        "input_resolution_hw": [240, 320],
        "resize_interpolation": "none_native_240x320",
        "train_label_smoothing": ft.TRAIN_LABEL_SMOOTHING,
        "val_label_smoothing": ft.VAL_LABEL_SMOOTHING,
        "ls_formula_abs_diff": ls_diff,
        "ls_formula_parity_passed": True,
        "val_unsmoothed_abs_diff": val_diff,
        "val_strictly_unsmoothed_passed": True,
        "head_weight_sha256": exp5c_meta["head_weight_sha256"],
        "head_weight_matches_s24_champion": head_sha_match,
        "cpu_rng_parity_vs_champion_passed": cpu_rng_parity,
        "cuda_rng_parity_vs_champion_passed": cuda_rng_parity,
        "all_12_blocks_full_8x7x7_no_clipping": all_full_877,
        "real_clip_decode_and_draw_parity_passed": True,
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
