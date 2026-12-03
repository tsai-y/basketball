"""Read-only post-run validation diagnostic for Exp 9 (Conditional Factorized Dual-Head p(t|x)p(m|t,x)).

Verifies exact CE and 8x8 confusion parity vs summary.json, saves per-clip z_type / z_make / joint_log_probs,
computes 4-class Type CE, conditional outcome CE given true type, 4x4 type confusion matrix,
mp0/mp1 zone & exact recall, 8-game breakdown, derived binary ties-aware ROC-AUC / AP / Brier / ECE,
and evaluates pre-registered promotion rules against s24 3.1 single-head baseline.
"""
import hashlib
import json
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from development.adjudicated_input_v1 import adapter as labels
from development.swin3d_t_eight_class_preproc31_v1 import data as p31_data
from development.swin3d_t_eight_class_v1.post_eval import (
    CLASSES,
    MAKE_INDICES,
    _binary_ranking_calibration,
    _macro_f1,
)
from . import formal_train as ft
from . import model as exp9_model

SHOT_TYPES = ("2p", "3p", "ft", "mp")


def main():
    t0 = time.time()
    run_dir = ft.RUN
    out_dir = ft.CURRENT / "swin3d_t_eight_class_preproc31_exp9_condhead_seed20261024_val_diagnostic_20261203_v1"
    out_dir.mkdir(parents=True, exist_ok=True)

    summary = json.loads((run_dir / "summary.json").read_text())
    ckpt_path = run_dir / "last.pt"
    ckpt_sha = hashlib.sha256(ckpt_path.read_bytes()).hexdigest()
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    model, _ = exp9_model.initialized(exp9_model.VARIANT, exp9_model.SEED)
    model.load_state_dict(ckpt["best_model"], strict=True)
    model.cuda().eval()

    rev = labels.LabelRevision()
    ds = p31_data.SwinEightClassPreproc31Dataset(
        "/home/tsai/projects/basketball",
        "validation",
        rev.ids("validation"),
        rev._manifest["reference"],
        mode=p31_data.CANONICAL_MODE,
    )
    dl = DataLoader(
        ds,
        batch_size=1,
        shuffle=False,
        num_workers=2,
        collate_fn=p31_data.SwinEightClassPreproc31Collator(mode=p31_data.CANONICAL_MODE),
    )

    rows = []
    loss_sum = 0.0
    type_ce_sum = 0.0
    make_bce_sum = 0.0
    cm8 = [[0] * 8 for _ in range(8)]
    cm4 = [[0] * 4 for _ in range(4)]

    # Capture pooled 768-D features via forward_pre_hook on model.head so we get z_type, z_make, joint_lp cleanly.
    captured_parts = {}

    def _capture_head(_module, inputs, output):
        feat = inputs[0]
        zt, zm, jlp = model.head.forward_parts(feat)
        captured_parts["z_type"] = zt.detach().float().cpu()[0]
        captured_parts["z_make"] = zm.detach().float().cpu()[0]
        captured_parts["joint_lp"] = jlp.detach().float().cpu()[0]

    hook = model.head.register_forward_hook(_capture_head)
    try:
        with torch.no_grad():
            for batch in dl:
                x = batch["tensor"].cuda(non_blocking=True)
                y8 = int(batch["targets"].item())
                yb = int(batch["binary_targets"].item())
                yt = y8 // 2
                logits = model(x).float().cpu()[0]
                zt = captured_parts["z_type"]
                zm = captured_parts["z_make"]
                jlp = captured_parts["joint_lp"]
                assert torch.allclose(logits, jlp, atol=1e-6), "Head output mismatch"

                joint_ce = float(F.cross_entropy(logits.unsqueeze(0), torch.tensor([y8])).item())
                d_tot, d_t, d_m = exp9_model.decomposed_loss(zt.unsqueeze(0), zm.unsqueeze(0), torch.tensor([y8]))
                assert abs(joint_ce - float(d_tot.item())) < 1e-5, "Per-sample CE decomposition mismatch"
                loss_sum += joint_ce
                type_ce_sum += float(d_t.item())
                make_bce_sum += float(d_m.item())

                probs = torch.exp(logits)
                pred8 = int(logits.argmax().item())
                pred_type = int(zt.argmax().item())
                pred_bin_argmax = int(labels.CLASS_TO_BINARY[pred8])
                p_make_sum = float(probs[MAKE_INDICES].sum().item())
                cm8[y8][pred8] += 1
                cm4[yt][pred_type] += 1
                rec = batch["records"][0]
                rows.append({
                    "video_id": rec["video_id"],
                    "source_group": rec["source_group"],
                    "true_class_id": y8,
                    "true_class": CLASSES[y8],
                    "true_type_id": yt,
                    "true_type": SHOT_TYPES[yt],
                    "true_binary": yb,
                    "pred_class_id": pred8,
                    "pred_class": CLASSES[pred8],
                    "pred_type_id": pred_type,
                    "pred_type": SHOT_TYPES[pred_type],
                    "pred_binary_from_8c_argmax": pred_bin_argmax,
                    "prob_make_sum": p_make_sum,
                    "z_type": [float(v) for v in zt.tolist()],
                    "z_make": [float(v) for v in zm.tolist()],
                    "joint_log_probs": [float(v) for v in logits.tolist()],
                })
    finally:
        hook.remove()

    n_val = len(rows)
    ce = loss_sum / n_val
    type_ce = type_ce_sum / n_val
    cond_make_ce = make_bce_sum / n_val
    ref_val = summary["selected_validation"]
    ce_diff = abs(ce - ref_val["ce"])
    cm_match = cm8 == ref_val["confusion_rows_true_columns_predicted"]
    assert ce_diff < 1e-5, f"CE mismatch: {ce} vs {ref_val['ce']}"
    assert cm_match, "8x8 confusion matrix mismatch"

    type_acc = sum(cm4[i][i] for i in range(4)) / n_val
    type_mf1, type_f1s = _macro_f1(cm4)
    type_recalls = [cm4[i][i] / sum(cm4[i]) for i in range(4)]

    mp_decomp = {}
    for cls_name, cid in (("mp0", 6), ("mp1", 7)):
        sub = [r for r in rows if r["true_class_id"] == cid]
        mp_decomp[cls_name] = {
            "count": len(sub),
            "exact_class_hits": sum(r["pred_class_id"] == cid for r in sub),
            "any_mp_zone_hits_from_8c": sum(r["pred_class_id"] in (6, 7) for r in sub),
            "type_head_mp_hits": sum(r["pred_type_id"] == 3 for r in sub),
            "derived_outcome_correct_hits": sum(r["pred_binary_from_8c_argmax"] == r["true_binary"] for r in sub),
            "pred_distribution": {CLASSES[c]: sum(r["pred_class_id"] == c for r in sub) for c in range(8)},
        }

    mp_zone_total_8c = mp_decomp["mp0"]["any_mp_zone_hits_from_8c"] + mp_decomp["mp1"]["any_mp_zone_hits_from_8c"]
    mp_zone_total_typehead = mp_decomp["mp0"]["type_head_mp_hits"] + mp_decomp["mp1"]["type_head_mp_hits"]

    rule1 = (ref_val["ce"] < 0.8030213375510755) and (ref_val["macro_f1"] > 0.6064011044314006)
    rule2 = (ref_val["ce"] <= 0.8080) and (ref_val["macro_f1"] >= 0.6164) and (mp_zone_total_8c > 48)

    overall_bin_cal = _binary_ranking_calibration(
        [r["true_binary"] for r in rows],
        [r["prob_make_sum"] for r in rows],
    )

    per_game = {}
    for g in sorted({r["source_group"] for r in rows}):
        sub = [r for r in rows if r["source_group"] == g]
        g_cm8 = [[0] * 8 for _ in range(8)]
        for r in sub:
            g_cm8[r["true_class_id"]][r["pred_class_id"]] += 1
        g_mf1, _ = _macro_f1(g_cm8)
        g_ce = float(np.mean([F.cross_entropy(torch.tensor([r["joint_log_probs"]]), torch.tensor([r["true_class_id"]])).item() for r in sub]))
        g_acc8 = sum(r["pred_class_id"] == r["true_class_id"] for r in sub) / len(sub)
        g_accb = sum(r["pred_binary_from_8c_argmax"] == r["true_binary"] for r in sub) / len(sub)
        g_cal = _binary_ranking_calibration(
            [r["true_binary"] for r in sub],
            [r["prob_make_sum"] for r in sub],
        )
        per_game[g] = {
            "count": len(sub),
            "val_ce": g_ce,
            "eight_class_acc": g_acc8,
            "eight_class_macro_f1": g_mf1,
            "derived_binary_acc": g_accb,
            "derived_binary_cal": g_cal,
        }

    jsonl_path = out_dir / "per_clip_logits.jsonl"
    jsonl_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    diag = {
        "schema": "swin3d_t_eight_class_exp9_condhead_val_diagnostic_v1",
        "elapsed_seconds": round(time.time() - t0, 3),
        "scope": {
            "read_only_validation_diagnostic": True,
            "training_updates": 0,
            "test_access": 0,
            "validation_clips": n_val,
            "validation_games": len(per_game),
            "preprocessing_mode": p31_data.CANONICAL_MODE,
            "binary_prob_definition": "sum_of_joint_probs_over_make_classes_1_3_5_7",
            "per_clip_logits_sha256": hashlib.sha256(jsonl_path.read_bytes()).hexdigest(),
        },
        "run_dir": str(run_dir),
        "seed": exp9_model.SEED,
        "best_epoch": summary["best_epoch"],
        "checkpoint_sha256": ckpt_sha,
        "reproduction_check": {
            "ce_recomputed": ce,
            "ce_summary": ref_val["ce"],
            "ce_abs_diff_vs_summary": ce_diff,
            "confusion_8x8_exact_match": cm_match,
            "ce_decomposition_check_abs_diff": abs(ce - (type_ce + cond_make_ce)),
        },
        "official_validation": ref_val,
        "four_type_diagnostics": {
            "class_order": list(SHOT_TYPES),
            "type_ce": type_ce,
            "conditional_make_ce_given_true_type": cond_make_ce,
            "type_accuracy": type_acc,
            "type_macro_f1": type_mf1,
            "type_recall_per_class": dict(zip(SHOT_TYPES, type_recalls)),
            "type_f1_per_class": dict(zip(SHOT_TYPES, type_f1s)),
            "confusion_4x4_rows_true_cols_pred": cm4,
        },
        "mp_decomposition": {
            **mp_decomp,
            "mp_combined_zone_hits_from_8c": mp_zone_total_8c,
            "mp_combined_zone_hits_from_type_head": mp_zone_total_typehead,
            "mp_combined_total": 214,
        },
        "preregistered_promotion_evaluation": {
            "rule_1_clear_win": rule1,
            "rule_2_comparable_ce_structural_win": rule2,
            "advance_to_seed20261025": bool(rule1 or rule2),
        },
        "derived_binary_ranking_calibration_prob_sum": overall_bin_cal,
        "per_game_validation": per_game,
    }
    (out_dir / "diagnostic.json").write_text(json.dumps(diag, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({
        "reproduction_check": diag["reproduction_check"],
        "four_type_diagnostics": diag["four_type_diagnostics"],
        "mp_decomposition": diag["mp_decomposition"],
        "promotion": diag["preregistered_promotion_evaluation"],
        "derived_binary_cal": overall_bin_cal,
    }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
