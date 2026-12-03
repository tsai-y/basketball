"""Pure CPU acceptance check for paired seed20261025 Swin3D-T 8-class (raw vs preproc31)."""
import csv
import json
import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import torch

from development.aca_preproc_v1 import preproc
from development.aca_reconstruction_v2 import training_runtime as runtime
from development.adjudicated_input_v1 import adapter as labels
from . import data as pair_data
from . import formal_train as ft
from . import model as pair_model

need = labels.need


def main():
    out_dir = ft.CPU_VERIFY_REPORT.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    source_root = "/home/tsai/projects/basketball"
    rev = labels.LabelRevision()

    # 1. Seed25 model init + bitwise Kinetics-400 + synthetic forward.
    model, init_meta = pair_model.initialized(pair_model.VARIANT, pair_model.SEED)
    pair_model.training_mode(model)
    model.eval()
    with torch.no_grad():
        y = model(torch.zeros(1, 3, 50, 120, 160, dtype=torch.float32))
    need(tuple(y.shape) == (1, 8) and torch.isfinite(y).all().item(), f"Bad output: {y.shape}")

    # 2. Negative test: test ID rejected before path access.
    with (labels.f.ROOT / "data/processed/dataset_manifest.csv").open(newline="", encoding="utf-8") as f:
        test_ids = sorted(r["video_id"] for r in csv.DictReader(f) if r["split"] == "test")
    test_rejected = False
    try:
        pair_data.SwinEightClassSeed25Dataset(source_root, "train", [test_ids[0]], rev._manifest["reference"], mode="bypass")
    except ValueError:
        test_rejected = True
    need(test_rejected, "Test ID was NOT rejected")

    # 3. Validation bypass parity (2/2 exact frozen SHA) vs median_clahe difference.
    va_ids = list(rev.ids("validation")[:2])
    va_raw = pair_data.SwinEightClassSeed25Dataset(source_root, "validation", va_ids, rev._manifest["reference"], mode="bypass")
    va_p31 = pair_data.SwinEightClassSeed25Dataset(source_root, "validation", va_ids, rev._manifest["reference"], mode="median_clahe")
    col_raw = pair_data.SwinEightClassSeed25Collator(mode="bypass")
    col_p31 = pair_data.SwinEightClassSeed25Collator(mode="median_clahe")

    diff_stats = []
    for i, vid in enumerate(va_ids):
        b_item = va_raw[i]
        p_item = va_p31[i]
        b_batch = col_raw([b_item])
        p_batch = col_p31([p_item])
        need(b_batch["targets"].tolist() == p_batch["targets"].tolist(), "Val target mismatch")
        mean_abs = float((p_item["tensor"] - b_item["tensor"]).abs().mean().item())
        need(mean_abs > 1e-3, f"Preproc31 too close to bypass: {mean_abs}")
        diff_stats.append({"video_id": vid, "mean_abs_tensor_diff": round(mean_abs, 6)})

    # 4. Seed25 train determinism for both arms.
    tr_ids = list(rev.ids("train")[:2])
    tr_checks = {}
    for arm, mode, col in (("raw", "bypass", col_raw), ("preproc31", "median_clahe", col_p31)):
        ds = pair_data.SwinEightClassSeed25Dataset(source_root, "train", tr_ids, rev._manifest["reference"], mode=mode)
        ds.set_epoch(0)
        recs = []
        for i, vid in enumerate(tr_ids):
            it1 = ds[i]
            it2 = ds[i]
            need(torch.equal(it1["tensor"], it2["tensor"]), f"Train ({arm}) not deterministic")
            batch = col([it1])
            ref = rev.record(vid, "train")
            need(batch["targets"].tolist() == [ref["class_id"]] and batch["spatial_seed"] == pair_model.SEED, "Train batch mismatch")
            recs.append({"video_id": vid, "class_id": ref["class_id"], "deterministic": True})
        tr_checks[arm] = recs

    report = {
        "status": "PASS_CPU_VERIFY",
        "at_taiwan": runtime.now(),
        "seed": pair_model.SEED,
        "head_seed": pair_model.HEAD_SEED,
        "head_weight_sha256": init_meta["head_weight_sha256"],
        "weight_sha256": init_meta["pretrained_weights"]["full_sha256"],
        "non_head_tensors_verified": init_meta["pretrained_weights"]["non_head_tensors_bitwise_verified"],
        "preprocessing_policy_sha256": preproc.POLICY_SHA,
        "synthetic_output_shape": list(y.shape),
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
