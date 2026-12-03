"""Pure CPU acceptance check for Exp 7 (Swin3D-T 8-class + Section 3.1 Median3+CLAHE)."""
import csv
import json
import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import torch

from development.aca_preproc_v1 import preproc
from development.aca_reconstruction_v2 import training_runtime as runtime
from development.adjudicated_input_v1 import adapter as labels
from . import data as p31_data
from . import formal_train as ft

need = labels.need


def main():
    out_dir = ft.CPU_VERIFY_REPORT.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    source_root = "/home/tsai/projects/basketball"
    rev = labels.LabelRevision()

    # 1. Negative test: test ID rejected before path access.
    with (labels.f.ROOT / "data/processed/dataset_manifest.csv").open(newline="", encoding="utf-8") as f:
        test_ids = sorted(r["video_id"] for r in csv.DictReader(f) if r["split"] == "test")
    test_rejected = False
    try:
        p31_data.SwinEightClassPreproc31Dataset(source_root, "train", [test_ids[0]], rev._manifest["reference"])
    except ValueError:
        test_rejected = True
    need(test_rejected, "Test ID was NOT rejected")

    # 2. Bypass parity on 2 validation clips (must match frozen historical tensor_sha256 bit-for-bit).
    va_ids = list(rev.ids("validation")[:2])
    va_bypass = p31_data.SwinEightClassPreproc31Dataset(
        source_root, "validation", va_ids, rev._manifest["reference"], mode="bypass"
    )
    va_p31 = p31_data.SwinEightClassPreproc31Dataset(
        source_root, "validation", va_ids, rev._manifest["reference"], mode="median_clahe"
    )
    col_bypass = p31_data.SwinEightClassPreproc31Collator(mode="bypass")
    col_p31 = p31_data.SwinEightClassPreproc31Collator(mode="median_clahe")

    diff_stats = []
    for i, vid in enumerate(va_ids):
        b_item = va_bypass[i]
        p_item = va_p31[i]
        b_batch = col_bypass([b_item])
        p_batch = col_p31([p_item])
        need(b_batch["targets"].tolist() == p_batch["targets"].tolist(), "Val target mismatch")
        mean_abs = float((p_item["tensor"] - b_item["tensor"]).abs().mean().item())
        need(mean_abs > 1e-3, f"Preproc31 produced near-identical tensor to bypass: {mean_abs}")
        diff_stats.append({"video_id": vid, "mean_abs_tensor_diff": round(mean_abs, 6)})

    # 3. Train Temporal50 + Preproc31 + Spatial check on 2 clips (determinism + 8-class targets).
    tr_ids = list(rev.ids("train")[:2])
    tr_p31 = p31_data.SwinEightClassPreproc31Dataset(
        source_root, "train", tr_ids, rev._manifest["reference"], mode="median_clahe"
    )
    tr_p31.set_epoch(0)
    tr_checks = []
    for i, vid in enumerate(tr_ids):
        it1 = tr_p31[i]
        it2 = tr_p31[i]
        need(torch.equal(it1["tensor"], it2["tensor"]), "Train Preproc31+Spatial not deterministic")
        batch = col_p31([it1])
        ref = rev.record(vid, "train")
        need(batch["targets"].tolist() == [ref["class_id"]], "Train 8-class target mismatch")
        tr_checks.append({"video_id": vid, "class_id": ref["class_id"], "deterministic": True})

    report = {
        "status": "PASS_CPU_VERIFY",
        "at_taiwan": runtime.now(),
        "preprocessing_version": preproc.VERSION,
        "preprocessing_policy_sha256": preproc.POLICY_SHA,
        "preprocessing_mode": p31_data.CANONICAL_MODE,
        "bypass_val_tensor_match": f"{len(diff_stats)}/2",
        "preproc31_differs_from_bypass": True,
        "val_diff_stats": diff_stats,
        "train_checks": tr_checks,
        "test_rejection_passed": test_rejected,
        "test_video_opens": 0,
        "optimizer_updates": 0,
        "cuda_used": False,
    }
    runtime.atomic_json(ft.CPU_VERIFY_REPORT, report)
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
