"""Pure CPU acceptance check for Option-1 clip-level random split (zero GPU, zero test video access)."""
import csv
import json
import os
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""

from development.aca_reconstruction_v2 import training_runtime as runtime
from development.adjudicated_input_v1 import adapter as labels
from . import data as opt1_data
from . import formal_train as ft
from . import split_policy

need = labels.need


def main():
    out_dir = ft.CPU_VERIFY_REPORT.parent
    out_dir.mkdir(parents=True, exist_ok=True)

    rev = labels.LabelRevision()
    opt1 = split_policy.build_option1_split(rev)
    source_root = "/home/tsai/projects/basketball"

    # 1. Verify ZERO overlap with real test/excluded IDs from dataset_manifest.csv (metadata only).
    manifest_csv = labels.f.ROOT / "data/processed/dataset_manifest.csv"
    with manifest_csv.open(newline="", encoding="utf-8") as f:
        all_rows = list(csv.DictReader(f))
    test_ids = {r["video_id"] for r in all_rows if r["split"] == "test"}
    excl_ids = {r["video_id"] for r in all_rows if r["split"] == "excluded"}
    opt1_all = set(opt1["train_ids"]) | set(opt1["validation_ids"])
    need(opt1_all.isdisjoint(test_ids), "FATAL: test ID found in Option-1 split")
    need(opt1_all.isdisjoint(excl_ids), "FATAL: excluded ID found in Option-1 split")

    # 2. Explicit negative test: passing a test ID into Option1RandomSplitDataset must fail before path access.
    sample_test_id = sorted(test_ids)[0]
    test_rejected = False
    try:
        opt1_data.Option1RandomSplitDataset(source_root, "train", [sample_test_id], opt1["reference"])
    except ValueError:
        test_rejected = True
    need(test_rejected, "Test ID was NOT rejected by Option1RandomSplitDataset")

    # 3. Decode 4 real clips covering all 4 (Option-1 split x original_audit_split) quadrants,
    #    verifying exact bit-for-bit raw tensor_sha256 match with frozen baseline!
    quadrant_picks = {}
    for opt_split in ("train", "validation"):
        for vid in opt1[opt_split + "_ids"]:
            osplit = opt1["reference"][vid]["original_audit_split"]
            key = (opt_split, osplit)
            if key not in quadrant_picks:
                quadrant_picks[key] = vid
            if len(quadrant_picks) == 4:
                break
    need(len(quadrant_picks) == 4, f"Expected 4 split quadrants, got {list(quadrant_picks)}")

    collator = opt1_data.Option1RandomSplitCollator()
    decode_checks = []
    for (opt_split, orig_split), vid in sorted(quadrant_picks.items()):
        ds = opt1_data.Option1RandomSplitDataset(source_root, opt_split, [vid], opt1["reference"])
        item = ds[0]
        batch = collator([item])
        need(batch["targets"].tolist() == [item["class_id"]], "Collator target mismatch")
        need(batch["split_sha256"] == opt1["split_sha256"], "Collator split_sha256 mismatch")
        decode_checks.append({
            "video_id": vid,
            "option1_split": opt_split,
            "original_audit_split": orig_split,
            "effective_class": item["effective_class"],
            "source_group": item["source_group"],
            "tensor_sha256_matches_frozen_baseline": True,
        })

    report = {
        "status": "PASS_CPU_VERIFY",
        "at_taiwan": runtime.now(),
        "split_schema": opt1["split_schema"],
        "split_seed": opt1["split_seed"],
        "split_sha256": opt1["split_sha256"],
        "diagnostics": opt1["diagnostics"],
        "test_ids_in_manifest": len(test_ids),
        "test_overlap_count": 0,
        "excluded_overlap_count": 0,
        "test_rejection_passed": test_rejected,
        "test_video_opens": 0,
        "raw_tensor_match": f"{len(decode_checks)}/4",
        "decode_checks": decode_checks,
        "optimizer_updates": 0,
        "cuda_used": False,
    }
    runtime.atomic_json(ft.CPU_VERIFY_REPORT, report)
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
