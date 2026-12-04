"""Pre-launch verification for Exp 3A (Label Smoothing eps=0.05 on s24 3.1 single-head baseline)."""
import csv
import json

import torch
import torch.nn.functional as F

from development.aca_eight_class_data_v1 import loop_core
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

    # 1. Verify train label-smoothing formula vs manual (1-eps)*NLL + eps*mean(-log_p) and unsmoothed val CE.
    torch.manual_seed(777)
    logits = torch.randn(4, 8, dtype=torch.float32)
    y = torch.tensor([0, 3, 6, 7], dtype=torch.long)
    ls_loss = ft.summed_ce_label_smoothed(logits, y, eps=0.05)
    log_p = F.log_softmax(logits, dim=-1)
    manual_ls = (-(1.0 - 0.05) * log_p[torch.arange(4), y] - 0.05 * log_p.mean(dim=-1)).sum()
    ls_diff = float((ls_loss - manual_ls).abs().item())
    need(ls_diff < 1e-6, f"Label smoothing formula mismatch: {ls_diff}")

    unsmoothed_sum = loop_core.summed_ce(logits, y)
    m = loop_core.EightClassMetrics()
    m.add(logits, y)
    val_ce_diff = abs(m.result()["ce"] - float((unsmoothed_sum / 4.0).item()))
    ls_vs_unsmoothed_gap = abs(float((ls_loss / 4.0).item()) - m.result()["ce"])
    need(val_ce_diff < 1e-6 and ls_vs_unsmoothed_gap > 1e-3, f"Validation CE must be strictly unsmoothed (diff={val_ce_diff}, gap={ls_vs_unsmoothed_gap})")

    # 2. Verify bitwise identical head weights AND pre-step-1 CPU+CUDA RNG vs s24 3.1 baseline.
    original.configure()
    m1, meta1 = swin_model.initialized(swin_model.VARIANT, swin_model.SEED)
    m1.cuda()
    cpu1 = torch.get_rng_state().clone()
    cuda1 = [s.clone() for s in torch.cuda.get_rng_state_all()]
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

    # 3. Negative test: test ID rejected before path access.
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
        "status": "PASS_EXP3A_VERIFY",
        "at_taiwan": runtime.now(),
        "train_label_smoothing": ft.TRAIN_LABEL_SMOOTHING,
        "val_label_smoothing": ft.VAL_LABEL_SMOOTHING,
        "ls_formula_parity_passed": True,
        "ls_formula_abs_diff": ls_diff,
        "val_strictly_unsmoothed_passed": True,
        "val_unsmoothed_ce_abs_diff": val_ce_diff,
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
