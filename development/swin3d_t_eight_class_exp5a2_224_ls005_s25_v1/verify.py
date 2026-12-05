"""Pre-launch verification for Exp 5A-2A seed20261025 paired confirmation."""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import torch

from development.aca_eight_class_data_v1 import gpu_readiness
from development.adjudicated_input_v1 import adapter as labels
from development.swin3d_t_eight_class_exp5a2_224_ls005_v1 import formal_train as s24_ft
from development.swin3d_t_eight_class_pair25_v1 import model as base_s25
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

    # 1. Pre-step-1 CPU + CUDA RNG parity & head_weight_sha256 vs s25 3.1 baseline.
    gpu_readiness.configure()
    _, base25_meta = base_s25.initialized(base_s25.VARIANT, base_s25.SEED)
    base_cpu_rng, base_cuda_rng = _rng_digests()

    gpu_readiness.configure()
    model, cur_meta = s25_model.initialized(s25_model.VARIANT, s25_model.SEED)
    cur_cpu_rng, cur_cuda_rng = _rng_digests()

    cpu_rng_parity = cur_cpu_rng == base_cpu_rng
    cuda_rng_parity = cur_cuda_rng == base_cuda_rng
    head_matches_s25 = cur_meta["head_weight_sha256"] == base25_meta["head_weight_sha256"]
    head_differs_s24 = cur_meta["head_weight_sha256"] != S24_HEAD_SHA
    assert cpu_rng_parity and cuda_rng_parity and head_matches_s25 and head_differs_s24

    # 2. Full (8, 7, 7) window check + deterministic GPU LS=0.05 step.
    gen = torch.Generator(device="cpu").manual_seed(20261205)
    x_synth = torch.randn(1, 3, 50, 224, 224, generator=gen, dtype=torch.float32).to(device)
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
    del model
    torch.cuda.empty_cache()

    def _one_ls_step():
        gpu_readiness.configure()
        m, _ = s25_model.initialized(s25_model.VARIANT, s25_model.SEED)
        m = m.to(device)
        s25_model.training_mode(m)
        out = m(x_synth)
        loss = s24_ft.summed_ce_label_smoothed(out, y_synth, eps=ft.TRAIN_LABEL_SMOOTHING)
        loss.backward()
        return (
            hashlib.sha256(out.detach().cpu().numpy().tobytes()).hexdigest(),
            hashlib.sha256(m.head.weight.grad.detach().cpu().numpy().tobytes()).hexdigest(),
        )

    gpu_det = _one_ls_step() == _one_ls_step()
    assert gpu_det

    # 3. Test-split rejection (zero test video opens).
    rev = labels.LabelRevision()
    test_rejected = False
    try:
        s25_data.SwinEightClassPreproc31Res224Seed25Dataset(
            "/home/tsai/projects/basketball", "test", ["dummy_test_id"], rev._manifest["reference"]
        )
    except ValueError:
        test_rejected = True
    assert test_rejected

    report = {
        "status": "PASS_EXP5A2_S25_VERIFY",
        "elapsed_seconds": round(time.time() - t0, 3),
        "seed": s25_model.SEED,
        "head_seed": s25_model.HEAD_SEED,
        "variant": s25_model.VARIANT,
        "input_resolution_hw": [224, 224],
        "train_label_smoothing": ft.TRAIN_LABEL_SMOOTHING,
        "val_label_smoothing": ft.VAL_LABEL_SMOOTHING,
        "head_weight_sha256": cur_meta["head_weight_sha256"],
        "head_weight_matches_s25_3_1_baseline": head_matches_s25,
        "head_weight_differs_from_s24": head_differs_s24,
        "cpu_rng_parity_vs_s25_baseline_passed": cpu_rng_parity,
        "cuda_rng_parity_vs_s25_baseline_passed": cuda_rng_parity,
        "all_12_blocks_full_8x7x7_no_clipping": all_full_877,
        "gpu_deterministic_ls_step_passed": gpu_det,
        "test_rejection_passed": test_rejected,
        "test_video_opens": 0,
    }
    out_path = Path(ft.VERIFY_REPORT)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
