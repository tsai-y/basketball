"""Pre-launch verification for Exp 5C seed20261025 paired confirmation (native 240x320 + LS=0.05)."""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import torch

from development.aca_eight_class_data_v1 import gpu_readiness
from development.adjudicated_input_v1 import adapter as labels
from development.swin3d_t_binary50_spatial_224_v1 import augment as aug224
from development.swin3d_t_eight_class_exp5a2_224_ls005_s25_v1 import model as champ_s25
from development.swin3d_t_eight_class_exp5a2_224_ls005_v1 import formal_train as s24_ls_ft
from development.swin3d_t_eight_class_exp5c_native240x320_v1 import augment as aug240
from . import data as s25_data
from . import formal_train as ft
from . import model as s25_model

S24_HEAD_SHA = "5f1446d59e64cfd7ddd31062cefd27c14ec09c0cf2f3de9eb2d333091c1494f5"


def _rng_digests() -> tuple[str, str]:
    cpu_sha = hashlib.sha256(torch.get_rng_state().numpy().tobytes()).hexdigest()
    cuda_sha = hashlib.sha256(torch.cuda.get_rng_state(0).cpu().numpy().tobytes()).hexdigest()
    return cpu_sha, cuda_sha


def main() -> None:
    t0 = time.time()
    assert torch.cuda.is_available(), "CUDA required"
    device = torch.device("cuda:0")

    # 1. Pre-step-1 CPU + CUDA RNG parity & head_weight_sha256 vs promoted s25 Exp 5A-2A champion.
    gpu_readiness.configure()
    _, champ25_meta = champ_s25.initialized(champ_s25.VARIANT, champ_s25.SEED)
    champ_cpu_rng, champ_cuda_rng = _rng_digests()

    gpu_readiness.configure()
    model, cur_meta = s25_model.initialized(s25_model.VARIANT, s25_model.SEED)
    cur_cpu_rng, cur_cuda_rng = _rng_digests()

    cpu_rng_parity = cur_cpu_rng == champ_cpu_rng
    cuda_rng_parity = cur_cuda_rng == champ_cuda_rng
    head_matches_s25 = cur_meta["head_weight_sha256"] == champ25_meta["head_weight_sha256"]
    head_differs_s24 = cur_meta["head_weight_sha256"] != S24_HEAD_SHA
    assert cpu_rng_parity and cuda_rng_parity and head_matches_s25 and head_differs_s24

    # 2. Full (8, 7, 7) window check at native 240x320.
    gen = torch.Generator(device="cpu").manual_seed(20261206)
    x_synth = torch.randn(1, 3, 50, 240, 320, generator=gen, dtype=torch.float32).to(device)
    y_synth = torch.tensor([6], dtype=torch.long, device=device)
    model = model.to(device).eval()
    with torch.no_grad():
        _ = model(x_synth)
    geoms = model.collect_last_runtime_geometries()
    all_full_877 = len(geoms) == 12 and all(
        g["geometry"]["actual_window_size"] == [8, 7, 7] and g["geometry"]["window_clipped"] is False
        for g in geoms
    )
    assert all_full_877

    # 3. Real 1-clip train & validation decode + s25 spatial draw parity vs aug224.
    base_plan = ft._base_plan()
    rev = labels.LabelRevision()
    tr_id = base_plan["train_ids"][0]
    va_id = base_plan["validation_ids"][0]
    tr_ds = s25_data.SwinEightClassPreproc31Native240x320Seed25Dataset(
        base_plan["source_root"], "train", [tr_id], rev._manifest["reference"]
    )
    tr_ds.set_epoch(0)
    tr_item = tr_ds[0]
    va_ds = s25_data.SwinEightClassPreproc31Native240x320Seed25Dataset(
        base_plan["source_root"], "validation", [va_id], rev._manifest["reference"]
    )
    va_item = va_ds[0]
    collator = s25_data.SwinEightClassPreproc31Native240x320Seed25Collator()
    tr_batch = collator([tr_item])
    va_batch = collator([va_item])
    draw_parity = aug240.parameters(s25_model.SEED, 0, tr_id) == aug224.parameters(s25_model.SEED, 0, tr_id)
    assert (
        tuple(tr_batch["tensor"].shape) == (1, 3, 50, 240, 320)
        and tuple(va_batch["tensor"].shape) == (1, 3, 50, 240, 320)
        and tr_item["metadata"]["resize_interpolation"] == "none_native_240x320"
        and va_item["metadata"]["resize_interpolation"] == "none_native_240x320"
        and draw_parity
    )

    # 4. Bitwise GPU deterministic LS=0.05 step + peak VRAM.
    del model
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)

    def _one_ls_step():
        gpu_readiness.configure()
        m, _ = s25_model.initialized(s25_model.VARIANT, s25_model.SEED)
        m = m.to(device)
        s25_model.training_mode(m)
        out = m(x_synth)
        loss = s24_ls_ft.summed_ce_label_smoothed(out, y_synth, eps=ft.TRAIN_LABEL_SMOOTHING)
        loss.backward()
        return (
            hashlib.sha256(out.detach().cpu().numpy().tobytes()).hexdigest(),
            hashlib.sha256(m.head.weight.grad.detach().cpu().numpy().tobytes()).hexdigest(),
        )

    gpu_det = _one_ls_step() == _one_ls_step()
    assert gpu_det
    peak_alloc_mib = round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 2)
    peak_reserved_mib = round(torch.cuda.max_memory_reserved(device) / (1024 ** 2), 2)

    # 5. Test-split rejection (zero test video opens).
    test_rejected = False
    try:
        s25_data.SwinEightClassPreproc31Native240x320Seed25Dataset(
            base_plan["source_root"], "test", ["dummy_test_id"], rev._manifest["reference"]
        )
    except ValueError:
        test_rejected = True
    assert test_rejected

    report = {
        "status": "PASS_EXP5C_S25_VERIFY",
        "elapsed_seconds": round(time.time() - t0, 3),
        "seed": s25_model.SEED,
        "head_seed": s25_model.HEAD_SEED,
        "variant": s25_model.VARIANT,
        "input_resolution_hw": [240, 320],
        "resize_interpolation": "none_native_240x320",
        "train_label_smoothing": ft.TRAIN_LABEL_SMOOTHING,
        "val_label_smoothing": ft.VAL_LABEL_SMOOTHING,
        "head_weight_sha256": cur_meta["head_weight_sha256"],
        "head_weight_matches_s25_champion": head_matches_s25,
        "head_weight_differs_from_s24": head_differs_s24,
        "cpu_rng_parity_vs_s25_champion_passed": cpu_rng_parity,
        "cuda_rng_parity_vs_s25_champion_passed": cuda_rng_parity,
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
