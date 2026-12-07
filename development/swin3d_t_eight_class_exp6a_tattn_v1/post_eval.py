"""Read-only post-run validation & temporal-attention diagnostic for Exp 6A."""
import hashlib
import json
import math
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from development.aca_eight_class_data_v1 import gpu_readiness
from development.adjudicated_input_v1 import adapter as labels
from development.swin3d_t_eight_class_exp5c_native240x320_v1 import data as exp5c_data
from development.swin3d_t_eight_class_v1.post_eval import (
    CLASSES,
    MAKE_INDICES,
    _binary_ranking_calibration,
    _macro_f1,
)
from . import formal_train as ft
from . import model as exp6a_model


def main():
    t0 = time.time()
    run_dir = ft.RUN
    out_dir = ft.CURRENT / "swin3d_t_eight_class_preproc31_exp6a_tattn_native240x320_ls005_seed20261024_val_diagnostic_20261207_v1"
    out_dir.mkdir(parents=True, exist_ok=True)

    plan = json.loads((run_dir / "plan.json").read_text())
    summary = json.loads((run_dir / "summary.json").read_text())
    ckpt_path = run_dir / "last.pt"
    ckpt_sha = hashlib.sha256(ckpt_path.read_bytes()).hexdigest()
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)

    gpu_readiness.configure()
    model, _ = exp6a_model.initialized(exp6a_model.VARIANT, exp6a_model.SEED)
    model.load_state_dict(ckpt["best_model"], strict=True)
    model.cuda().eval()

    rev = labels.LabelRevision()
    ds = exp5c_data.SwinEightClassPreproc31Native240x320Dataset(
        "/home/tsai/projects/basketball",
        "validation",
        rev.ids("validation"),
        rev._manifest["reference"],
        mode=exp5c_data.CANONICAL_MODE,
    )
    dl = DataLoader(
        ds,
        batch_size=1,
        shuffle=False,
        num_workers=2,
        collate_fn=exp5c_data.SwinEightClassPreproc31Native240x320Collator(mode=exp5c_data.CANONICAL_MODE),
    )

    rows = []
    loss_sum = 0.0
    type_ce_sum = 0.0
    logit_l2_sum = 0.0
    cm8 = [[0] * 8 for _ in range(8)]
    cm4 = [[0] * 4 for _ in range(4)]
    alphas = []
    with torch.no_grad():
        for batch in dl:
            x = batch["tensor"].cuda(non_blocking=True)
            y8 = int(batch["targets"].item())
            yb = int(batch["binary_targets"].item())
            yt = y8 // 2
            logits_gpu, alpha_gpu = model.forward_with_attention(x)
            logits = logits_gpu.float().cpu()[0]
            alpha = alpha_gpu.float().cpu()[0].numpy()
            alphas.append(alpha)
            logit_l2_sum += float(logits.norm().item())
            loss_sum += float(F.cross_entropy(logits.unsqueeze(0), torch.tensor([y8])).item())
            probs = F.softmax(logits, dim=0)
            type_probs = torch.stack([probs[2 * t] + probs[2 * t + 1] for t in range(4)])
            type_ce_sum += float(-torch.log(type_probs[yt].clamp_min(1e-12)).item())
            pred8 = int(logits.argmax().item())
            pred_type = int(type_probs.argmax().item())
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
                "true_binary": yb,
                "pred_class_id": pred8,
                "pred_class": CLASSES[pred8],
                "pred_type_id_prob_sum": pred_type,
                "pred_binary_from_8c_argmax": pred_bin_argmax,
                "prob_make_sum": p_make_sum,
                "logits": [float(v) for v in logits.tolist()],
            })

    n_val = len(rows)
    ce = loss_sum / n_val
    type_ce = type_ce_sum / n_val
    cond_outcome_ce = ce - type_ce
    mean_logit_l2 = logit_l2_sum / n_val
    ref_val = summary["selected_validation"]
    ce_diff = abs(ce - ref_val["ce"])
    cm_match = cm8 == ref_val["confusion_rows_true_columns_predicted"]
    assert ce_diff < 1e-5, f"CE mismatch: {ce} vs {ref_val['ce']}"
    assert cm_match, "8x8 confusion matrix mismatch"

    alpha_arr = np.stack(alphas, axis=0)  # [N, 25]
    entropies = -(alpha_arr * np.log(np.clip(alpha_arr, 1e-12, 1.0))).sum(axis=1)
    eff_len = np.exp(entropies)
    peak_idx = alpha_arr.argmax(axis=1)
    peak_hist = [int((peak_idx == i).sum()) for i in range(25)]
    tattn_summary = {
        "mean_alpha_25": [round(float(v), 5) for v in alpha_arr.mean(axis=0).tolist()],
        "mean_entropy_nats": float(entropies.mean()),
        "max_possible_entropy_nats": float(math.log(25.0)),
        "mean_effective_positions_out_of_25": float(eff_len.mean()),
        "min_effective_positions": float(eff_len.min()),
        "max_effective_positions": float(eff_len.max()),
        "mean_max_weight": float(alpha_arr.max(axis=1).mean()),
        "peak_token_histogram_0_to_24": peak_hist,
    }

    mp_decomp = {}
    for cls_name, cid in (("mp0", 6), ("mp1", 7)):
        sub = [r for r in rows if r["true_class_id"] == cid]
        mp_decomp[cls_name] = {
            "count": len(sub),
            "exact_class_hits": sum(r["pred_class_id"] == cid for r in sub),
            "any_mp_zone_hits": sum(r["pred_class_id"] in (6, 7) for r in sub),
            "derived_outcome_correct_hits": sum(r["pred_binary_from_8c_argmax"] == r["true_binary"] for r in sub),
            "pred_distribution": {CLASSES[c]: sum(r["pred_class_id"] == c for r in sub) for c in range(8)},
        }

    mp_to_2p = sum(r["true_class_id"] in (6, 7) and r["pred_class_id"] in (0, 1) for r in rows)
    mp_to_3p = sum(r["true_class_id"] in (6, 7) and r["pred_class_id"] in (2, 3) for r in rows)
    two_to_mp = sum(r["true_class_id"] in (0, 1) and r["pred_class_id"] in (6, 7) for r in rows)
    three_to_mp = sum(r["true_class_id"] in (2, 3) and r["pred_class_id"] in (6, 7) for r in rows)
    ft_to_mp = sum(r["true_class_id"] in (4, 5) and r["pred_class_id"] in (6, 7) for r in rows)
    mp_boundary_errors = {
        "mp_to_2p": mp_to_2p,
        "mp_to_3p": mp_to_3p,
        "mp_to_2p_or_3p": mp_to_2p + mp_to_3p,
        "2p_to_mp": two_to_mp,
        "3p_to_mp": three_to_mp,
        "2p_or_3p_to_mp": two_to_mp + three_to_mp,
        "ft_to_mp": ft_to_mp,
        "total_pred_mp_zone": sum(r["pred_class_id"] in (6, 7) for r in rows),
    }

    thr = plan["preregistered_promotion"]["thresholds"]
    rule1 = (ref_val["ce"] < float(thr["rule_1_val_ce_lt"])) and (
        ref_val["macro_f1"] > float(thr["rule_1_macro_f1_gt"])
    )
    rule2 = (
        (ref_val["ce"] <= float(thr["rule_2_val_ce_le"]))
        and (ref_val["macro_f1"] >= float(thr["rule_2_macro_f1_ge"]))
        and (ref_val["accuracy"] >= float(thr["rule_2_accuracy_ge"]))
    )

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
        g_ce = float(np.mean([F.cross_entropy(torch.tensor([r["logits"]]), torch.tensor([r["true_class_id"]])).item() for r in sub]))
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
        "schema": "swin3d_t_eight_class_exp6a_tattn_native240x320_ls005_val_diagnostic_v1",
        "elapsed_seconds": round(time.time() - t0, 3),
        "scope": {
            "read_only_validation_diagnostic": True,
            "training_updates": 0,
            "test_access": 0,
            "validation_clips": n_val,
            "validation_games": len(per_game),
            "input_resolution_hw": [240, 320],
            "train_label_smoothing": ft.TRAIN_LABEL_SMOOTHING,
            "val_label_smoothing": ft.VAL_LABEL_SMOOTHING,
            "per_clip_logits_sha256": hashlib.sha256(jsonl_path.read_bytes()).hexdigest(),
        },
        "run_dir": str(run_dir),
        "seed": exp6a_model.SEED,
        "best_epoch": summary["best_epoch"],
        "checkpoint_sha256": ckpt_sha,
        "mean_logit_l2": mean_logit_l2,
        "reproduction_check": {
            "ce_recomputed": ce,
            "ce_summary": ref_val["ce"],
            "ce_abs_diff_vs_summary": ce_diff,
            "confusion_8x8_exact_match": cm_match,
        },
        "official_validation": ref_val,
        "four_type_ce_from_prob_sum": type_ce,
        "cond_outcome_ce_from_prob_sum": cond_outcome_ce,
        "confusion_4x4_from_prob_sum": cm4,
        "mp_decomposition": mp_decomp,
        "mp_boundary_errors": mp_boundary_errors,
        "temporal_attention_summary": tattn_summary,
        "preregistered_promotion_evaluation": {
            "thresholds_loaded_from_plan": thr,
            "rule_1_clear_win": rule1,
            "rule_2_comparable_ce_macro_f1_win": rule2,
            "advance_to_seed20261025": bool(rule1 or rule2),
        },
        "derived_binary_ranking_calibration_prob_sum": overall_bin_cal,
        "per_game_validation": per_game,
    }
    (out_dir / "diagnostic.json").write_text(json.dumps(diag, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({
        "reproduction_check": diag["reproduction_check"],
        "mean_logit_l2": mean_logit_l2,
        "four_type_ce_from_prob_sum": type_ce,
        "cond_outcome_ce_from_prob_sum": cond_outcome_ce,
        "mp_boundary_errors": mp_boundary_errors,
        "temporal_attention_summary": tattn_summary,
        "promotion": diag["preregistered_promotion_evaluation"],
        "derived_binary_cal": overall_bin_cal,
    }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
