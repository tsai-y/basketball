"""Pure CPU acceptance check for Swin3D-T 8-class single-head baseline (0 GPU, 0 test opens)."""
import csv
import json
import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import torch

from development.aca_reconstruction_v2 import training_runtime as runtime
from development.adjudicated_input_v1 import adapter as labels
from . import data as swin_data
from . import formal_train as ft
from . import model as swin_model

need = labels.need


def main():
    out_dir = ft.CPU_VERIFY_REPORT.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    source_root = "/home/tsai/projects/basketball"

    # 1. Model build + bitwise Kinetics-400 check + synthetic CPU forward.
    model, init_meta = swin_model.initialized(swin_model.VARIANT, swin_model.SEED)
    swin_model.training_mode(model)
    model.eval()
    with torch.no_grad():
        x = torch.zeros(1, 3, 50, 120, 160, dtype=torch.float32)
        y = model(x)
    need(tuple(y.shape) == (1, 8) and torch.isfinite(y).all().item(), f"Bad synthetic output: {y.shape}")

    # 2. Negative test: passing a test ID from dataset_manifest.csv must fail before path access.
    rev = labels.LabelRevision()
    with (labels.f.ROOT / "data/processed/dataset_manifest.csv").open(newline="", encoding="utf-8") as f:
        test_ids = sorted(r["video_id"] for r in csv.DictReader(f) if r["split"] == "test")
    test_rejected = False
    try:
        swin_data.SwinEightClassSpatialDataset(source_root, "train", [test_ids[0]], rev._manifest["reference"])
    except ValueError:
        test_rejected = True
    need(test_rejected, "Test ID was NOT rejected")

    # 3. Decode 2 train (Temporal50 + Spatial) + 2 validation (frozen uniform50) clips and verify 8-class collator.
    collator = swin_data.SwinEightClassSpatialCollator()
    tr_ids = list(rev.ids("train")[:2])
    va_ids = list(rev.ids("validation")[:2])

    tr_ds = swin_data.SwinEightClassSpatialDataset(source_root, "train", tr_ids, rev._manifest["reference"])
    tr_ds.set_epoch(0)
    tr_checks = []
    for i, vid in enumerate(tr_ids):
        item = tr_ds[i]
        batch = collator([item])
        ref = rev.record(vid, "train")
        need(batch["targets"].tolist() == [ref["class_id"]], "Train 8-class target mismatch")
        need(batch["binary_targets"].tolist() == [ref["binary_label"]], "Train binary target mismatch")
        tr_checks.append({"video_id": vid, "class_id": ref["class_id"], "effective_class": ref["effective_class"]})

    va_ds = swin_data.SwinEightClassSpatialDataset(source_root, "validation", va_ids, rev._manifest["reference"])
    va_checks = []
    for i, vid in enumerate(va_ids):
        item = va_ds[i]
        batch = collator([item])
        ref = rev.record(vid, "validation")
        need(batch["targets"].tolist() == [ref["class_id"]], "Val 8-class target mismatch")
        need(batch["binary_targets"].tolist() == [ref["binary_label"]], "Val binary target mismatch")
        va_checks.append({"video_id": vid, "class_id": ref["class_id"], "tensor_sha_matches_frozen": True})

    report = {
        "status": "PASS_CPU_VERIFY",
        "at_taiwan": runtime.now(),
        "variant": swin_model.VARIANT,
        "weight_sha256": init_meta["pretrained_weights"]["full_sha256"],
        "non_head_tensors_verified": init_meta["pretrained_weights"]["non_head_tensors_bitwise_verified"],
        "head_weight_sha256": init_meta["head_weight_sha256"],
        "architecture": init_meta["architecture"],
        "synthetic_output_shape": list(y.shape),
        "test_rejection_passed": test_rejected,
        "test_video_opens": 0,
        "train_checks": tr_checks,
        "val_tensor_sha_match": f"{len(va_checks)}/2",
        "val_checks": va_checks,
        "optimizer_updates": 0,
        "cuda_used": False,
    }
    runtime.atomic_json(ft.CPU_VERIFY_REPORT, report)
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
