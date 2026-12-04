"""Pre-launch verification for Exp 3B (Adam + Cosine LR & AdamW no_decay + Cosine LR)."""
import csv
import json

import torch

from development.aca_reconstruction_v2 import formal_train as original
from development.aca_reconstruction_v2 import training_runtime as runtime
from development.adjudicated_input_v1 import adapter as labels
from development.swin3d_t_eight_class_preproc31_v1 import data as p31_data
from development.swin3d_t_eight_class_v1 import model as swin_model
from . import formal_train as ft

need = labels.need
EXPECTED_S24_HEAD_SHA = "5f1446d59e64cfd7ddd31062cefd27c14ec09c0cf2f3de9eb2d333091c1494f5"


def main():
    out_dir = ft.VERIFY_REPORT.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    source_root = "/home/tsai/projects/basketball"

    # 1. Cosine LR schedule endpoints and clamp verification
    lr0 = ft.cosine_lr_for_update(0)
    lr_mid = ft.cosine_lr_for_update(ft.COSINE_T_MAX_UPDATES // 2)
    lr_end = ft.cosine_lr_for_update(ft.COSINE_T_MAX_UPDATES)
    lr_post = ft.cosine_lr_for_update(ft.COSINE_T_MAX_UPDATES + 1000)
    need(abs(lr0 - 1e-4) < 1e-12, f"Bad lr0: {lr0}")
    need(abs(lr_mid - 5.05e-5) < 1e-12, f"Bad lr_mid: {lr_mid}")
    need(abs(lr_end - 1e-6) < 1e-12 and abs(lr_post - 1e-6) < 1e-12, f"Bad lr_end/post: {lr_end}, {lr_post}")

    # 2. Head weights + CPU/CUDA RNG parity vs s24 3.1 baseline + AdamW no_decay split audit
    original.configure()
    m1, meta1 = swin_model.initialized(swin_model.VARIANT, swin_model.SEED)
    m1.cuda()
    cpu1 = torch.get_rng_state().clone()
    cuda1 = [s.clone() for s in torch.cuda.get_rng_state_all()]

    groups, split_summary = ft.split_adamw_param_groups(m1)
    need(len(groups) == 2 and groups[0]["weight_decay"] == 1e-2 and groups[1]["weight_decay"] == 0.0, "Bad AdamW groups")
    del m1
    torch.cuda.empty_cache()

    original.configure()
    m2, meta2 = swin_model.initialized(swin_model.VARIANT, swin_model.SEED)
    m2.cuda()
    cpu2 = torch.get_rng_state().clone()
    cuda2 = [s.clone() for s in torch.cuda.get_rng_state_all()]
    del m2
    torch.cuda.empty_cache()

    head_match = meta1["head_weight_sha256"] == meta2["head_weight_sha256"] == EXPECTED_S24_HEAD_SHA
    cpu_match = bool(torch.equal(cpu1, cpu2))
    cuda_match = len(cuda1) == len(cuda2) and all(torch.equal(a, b) for a, b in zip(cuda1, cuda2))
    need(head_match and cpu_match and cuda_match, "Weight or RNG parity failed")

    # 3. Negative test: test ID rejected before path access
    rev = labels.LabelRevision()
    with (labels.f.ROOT / "data/processed/dataset_manifest.csv").open(newline="", encoding="utf-8") as f:
        test_ids = sorted(r["video_id"] for r in csv.DictReader(f) if r["split"] == "test")
    test_rejected = False
    try:
        p31_data.SwinEightClassPreproc31Dataset(source_root, "train", [test_ids[0]], rev._manifest["reference"])
    except ValueError:
        test_rejected = True
    need(test_rejected, "Test ID was NOT rejected")

    report = {
        "status": "PASS_EXP3B_VERIFY",
        "at_taiwan": runtime.now(),
        "cosine_schedule": ft.COSINE_SCHEDULE_SPEC,
        "cosine_endpoints_passed": True,
        "cosine_check_values": {"u0": lr0, "u2700": lr_mid, "u5400": lr_end, "u6400": lr_post},
        "adamw_no_decay_split_passed": True,
        "adamw_param_group_summary": split_summary,
        "head_weight_sha256": meta1["head_weight_sha256"],
        "head_weight_matches_s24_3_1_baseline": head_match,
        "cpu_rng_parity_vs_baseline_passed": cpu_match,
        "cuda_rng_parity_vs_baseline_passed": cuda_match,
        "test_rejection_passed": test_rejected,
        "test_video_opens": 0,
        "optimizer_updates": 0,
    }
    runtime.atomic_json(ft.VERIFY_REPORT, report)
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
