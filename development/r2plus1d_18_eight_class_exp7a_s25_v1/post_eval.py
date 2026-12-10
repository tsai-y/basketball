"""Read-only post-run validation & 4-row cross-seed confirmation diagnostic for Exp 7A-s25."""
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from development.aca_eight_class_data_v1 import gpu_readiness
from development.adjudicated_input_v1 import adapter as labels
from development.swin3d_t_eight_class_v1.post_eval import (
    CLASSES,
    MAKE_INDICES,
    _binary_ranking_calibration,
    _macro_f1,
)
from . import data as s25_data
from . import formal_train as ft
from . import model as s25_model


OUT_DIR = (
    ft.CURRENT
    / "r2plus1d_18_eight_class_preproc31_exp7a_native240x320_ls005_seed20261025_val_diagnostic_20261210_v1"
)
LAUNCH_PLAN = ft.CURRENT / "r2plus1d_18_eight_class_exp7a_s25_launch_20261209_v1/plan.json"
S24_FUSION_SUMMARY = (
    ft.CURRENT
    / "r2plus1d_18_eight_class_preproc31_exp7a_native240x320_ls005_seed20261024_val_diagnostic_20261209_v1"
    / "fusion_comparison_summary.json"
)


def _load_jsonl_verified(path: Path, expected_sha256: str | None = None):
    raw_bytes = path.read_bytes()
    actual_sha = hashlib.sha256(raw_bytes).hexdigest()
    if expected_sha256 is not None:
        assert actual_sha == expected_sha256, f"SHA mismatch for {path}: {actual_sha} != {expected_sha256}"
    rows = [json.loads(line) for line in raw_bytes.decode("utf-8").splitlines() if line.strip()]
    assert len(rows) == 1547, f"Expected 1547 rows in {path}, got {len(rows)}"
    ids = [r["video_id"] for r in rows]
    assert len(set(ids)) == 1547, f"Non-unique video_ids in {path}"
    return rows, actual_sha


def _eval_probs(probs_np: np.ndarray, meta_rows: list[dict]):
    """Evaluate exact 8-class, 4-type, conditional outcome, mp boundary, and derived binary metrics."""
    n = len(meta_rows)
    assert probs_np.shape == (n, 8)
    probs_clipped = np.clip(probs_np, 1e-12, 1.0)
    cm8 = [[0] * 8 for _ in range(8)]
    cm4 = [[0] * 4 for _ in range(4)]

    loss_sum = 0.0
    t4_loss_sum = 0.0
    preds8 = []
    preds_bin = []
    prob_make = []
    true_bin = []

    for i, r in enumerate(meta_rows):
        y8 = r["true_class_id"]
        yb = r["true_binary"]
        yt = y8 // 2
        p = probs_clipped[i]
        loss_sum += float(-np.log(p[y8]))
        tp = np.array([p[2 * t] + p[2 * t + 1] for t in range(4)], dtype=np.float64)
        tp_clipped = np.clip(tp, 1e-12, 1.0)
        t4_loss_sum += float(-np.log(tp_clipped[yt]))
        pred8 = int(np.argmax(probs_np[i]))  # argmax tie breaks to lowest index
        pred_t = int(np.argmax(tp))
        pred_b = int(labels.CLASS_TO_BINARY[pred8])
        p_make = float(sum(probs_np[i][idx] for idx in MAKE_INDICES))
        cm8[y8][pred8] += 1
        cm4[yt][pred_t] += 1
        preds8.append(pred8)
        preds_bin.append(pred_b)
        prob_make.append(p_make)
        true_bin.append(yb)

    ce = loss_sum / n
    t4_ce = t4_loss_sum / n
    cond_ce = ce - t4_ce
    acc8 = sum(p == r["true_class_id"] for p, r in zip(preds8, meta_rows)) / n
    macro_f1, f1_per_class = _macro_f1(cm8)

    mp_zone = sum(r["true_class_id"] in (6, 7) and p in (6, 7) for p, r in zip(preds8, meta_rows))
    mp0_hit = sum(r["true_class_id"] == 6 and p == 6 for p, r in zip(preds8, meta_rows))
    mp1_hit = sum(r["true_class_id"] == 7 and p == 7 for p, r in zip(preds8, meta_rows))
    mp_to_2p = sum(r["true_class_id"] in (6, 7) and p in (0, 1) for p, r in zip(preds8, meta_rows))
    mp_to_3p = sum(r["true_class_id"] in (6, 7) and p in (2, 3) for p, r in zip(preds8, meta_rows))
    two_to_mp = sum(r["true_class_id"] in (0, 1) and p in (6, 7) for p, r in zip(preds8, meta_rows))
    three_to_mp = sum(r["true_class_id"] in (2, 3) and p in (6, 7) for p, r in zip(preds8, meta_rows))
    bin_acc = sum(pb == tb for pb, tb in zip(preds_bin, true_bin)) / n
    cal = _binary_ranking_calibration(true_bin, prob_make)

    return {
        "n": n,
        "ce": ce,
        "t4_ce": t4_ce,
        "cond_ce": cond_ce,
        "acc8": acc8,
        "macro_f1": macro_f1,
        "f1_per_class": f1_per_class,
        "mp_zone": mp_zone,
        "mp0": mp0_hit,
        "mp1": mp1_hit,
        "mp_to_2p": mp_to_2p,
        "mp_to_3p": mp_to_3p,
        "2p_to_mp": two_to_mp,
        "3p_to_mp": three_to_mp,
        "bin_acc": bin_acc,
        "cal": cal,
        "confusion_8x8": cm8,
    }, preds8


def _eval_subset(probs_np: np.ndarray, meta_rows: list[dict], indices: list[int]):
    sub_probs = probs_np[indices]
    sub_rows = [meta_rows[i] for i in indices]
    res, _ = _eval_probs(sub_probs, sub_rows)
    return res


def _softmax_rows(rows: list[dict]) -> np.ndarray:
    logits = torch.tensor([r["logits"] for r in rows], dtype=torch.float64)
    return F.softmax(logits, dim=1).numpy()


def main():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--fusion-only", action="store_true", help="Reuse verified diagnostic.json and per_clip_logits.jsonl")
    args = parser.parse_args()

    t0 = time.time()
    run_dir = ft.RUN
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    plan = json.loads(LAUNCH_PLAN.read_text(encoding="utf-8"))
    prereg = plan["preregistered_confirmation_s25"]
    swin25_exact_ce = float(prereg["comparison_A_same_seed_single_model"]["baseline_exact_val_ce"])
    swin25_exact_f1 = float(prereg["comparison_A_same_seed_single_model"]["baseline_exact_macro_f1"])
    comp_b_ce_thresh = float(
        prereg["comparison_B_primary_50_50_fusion"]["registered_pass_rule_both_required_unrounded_candidate"]["val_ce_lt"]
    )
    comp_b_f1_thresh = float(
        prereg["comparison_B_primary_50_50_fusion"]["registered_pass_rule_both_required_unrounded_candidate"]["macro_f1_ge"]
    )

    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    history = json.loads((run_dir / "history.json").read_text(encoding="utf-8"))
    assert summary["status"] == "completed"
    assert summary["test_run"] is False
    assert len(history) == summary["completed_epochs"]
    assert summary["updates"] == summary["completed_epochs"] * 450

    # Verify best_epoch strictly matches earliest minimum CE in history.
    best_hist = min(history, key=lambda r: (r["validation"]["ce"], r["epoch"]))
    assert best_hist["epoch"] == summary["best_epoch"]

    ckpt_path = run_dir / "last.pt"
    ckpt_sha = hashlib.sha256(ckpt_path.read_bytes()).hexdigest()
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)

    # Verify ALL 37 BN3d layers (111 stat tensors) in BOTH best_model and final model match K400 bitwise.
    raw_k400 = torch.load(s25_model.WEIGHTS, map_location="cpu", weights_only=True)
    bn_stat_keys = sorted(
        [k for k in raw_k400 if k.endswith(("running_mean", "running_var", "num_batches_tracked"))]
    )
    assert len(bn_stat_keys) == 111
    bn_best_exact = all(
        torch.equal(raw_k400[k].cpu(), ckpt["best_model"]["backbone." + k].cpu()) for k in bn_stat_keys
    )
    bn_final_exact = all(
        torch.equal(raw_k400[k].cpu(), ckpt["model"]["backbone." + k].cpu()) for k in bn_stat_keys
    )
    assert bn_best_exact, "BN3d running stats drifted in best_model!"
    assert bn_final_exact, "BN3d running stats drifted in final model!"

    jsonl_path = OUT_DIR / "per_clip_logits.jsonl"
    diag_path = OUT_DIR / "diagnostic.json"

    if args.fusion_only:
        diag = json.loads(diag_path.read_text(encoding="utf-8"))
        assert diag["checkpoint_sha256"] == ckpt_sha
        cnn_s25_logits_sha = diag["scope"]["per_clip_logits_sha256"]
        assert hashlib.sha256(jsonl_path.read_bytes()).hexdigest() == cnn_s25_logits_sha
    else:
        gpu_readiness.configure()
        model, _ = s25_model.initialized(s25_model.VARIANT, s25_model.SEED)
        model.load_state_dict(ckpt["best_model"], strict=True)
        model.cuda().eval()

        rev = labels.LabelRevision()
        ds = s25_data.R2Plus1D18Preproc31Native240x320Seed25Dataset(
            "/home/tsai/projects/basketball",
            "validation",
            rev.ids("validation"),
            rev._manifest["reference"],
            mode=s25_data.CANONICAL_MODE,
        )
        dl = DataLoader(
            ds,
            batch_size=1,
            shuffle=False,
            num_workers=2,
            collate_fn=s25_data.R2Plus1D18Preproc31Native240x320Seed25Collator(mode=s25_data.CANONICAL_MODE),
        )

        rows = []
        loss_sum = 0.0
        type_ce_sum = 0.0
        logit_l2_sum = 0.0
        cm8 = [[0] * 8 for _ in range(8)]
        cm4 = [[0] * 4 for _ in range(4)]
        with torch.no_grad():
            for batch in dl:
                x = batch["tensor"].cuda(non_blocking=True)
                y8 = int(batch["targets"].item())
                yb = int(batch["binary_targets"].item())
                yt = y8 // 2
                logits = model(x).float().cpu()[0]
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
        assert n_val == 1547
        ce = loss_sum / n_val
        type_ce = type_ce_sum / n_val
        cond_outcome_ce = ce - type_ce
        mean_logit_l2 = logit_l2_sum / n_val
        ref_val = summary["selected_validation"]
        ce_diff = abs(ce - ref_val["ce"])
        cm_match = cm8 == ref_val["confusion_rows_true_columns_predicted"]
        assert ce_diff < 1e-5, f"CE mismatch: {ce} vs {ref_val['ce']}"
        assert cm_match, "8x8 confusion matrix mismatch"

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

        overall_bin_cal = _binary_ranking_calibration(
            [r["true_binary"] for r in rows],
            [r["prob_make_sum"] for r in rows],
        )

        per_game_diag = {}
        for g in sorted({r["source_group"] for r in rows}):
            sub = [r for r in rows if r["source_group"] == g]
            g_cm8 = [[0] * 8 for _ in range(8)]
            for r in sub:
                g_cm8[r["true_class_id"]][r["pred_class_id"]] += 1
            g_mf1, _ = _macro_f1(g_cm8)
            g_ce = float(
                np.mean([F.cross_entropy(torch.tensor([r["logits"]]), torch.tensor([r["true_class_id"]])).item() for r in sub])
            )
            g_acc8 = sum(r["pred_class_id"] == r["true_class_id"] for r in sub) / len(sub)
            g_accb = sum(r["pred_binary_from_8c_argmax"] == r["true_binary"] for r in sub) / len(sub)
            g_cal = _binary_ranking_calibration(
                [r["true_binary"] for r in sub],
                [r["prob_make_sum"] for r in sub],
            )
            per_game_diag[g] = {
                "count": len(sub),
                "val_ce": g_ce,
                "eight_class_acc": g_acc8,
                "eight_class_macro_f1": g_mf1,
                "derived_binary_acc": g_accb,
                "derived_binary_cal": g_cal,
            }

        jsonl_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
        cnn_s25_logits_sha = hashlib.sha256(jsonl_path.read_bytes()).hexdigest()

        diag = {
            "schema": "r2plus1d_18_eight_class_exp7a_s25_native240x320_ls005_val_diagnostic_v1",
            "elapsed_seconds": round(time.time() - t0, 3),
            "scope": {
                "read_only_validation_diagnostic": True,
                "training_updates": 0,
                "test_access": 0,
                "validation_clips": n_val,
                "validation_games": len(per_game_diag),
                "input_resolution_hw": [240, 320],
                "train_label_smoothing": ft.TRAIN_LABEL_SMOOTHING,
                "val_label_smoothing": ft.VAL_LABEL_SMOOTHING,
                "all_111_bn3d_running_stat_tensors_best_bitwise_unchanged": bn_best_exact,
                "all_111_bn3d_running_stat_tensors_final_bitwise_unchanged": bn_final_exact,
                "per_clip_logits_sha256": cnn_s25_logits_sha,
            },
            "run_dir": str(run_dir),
            "seed": s25_model.SEED,
            "head_seed": s25_model.HEAD_SEED,
            "completed_epochs": summary["completed_epochs"],
            "updates": summary["updates"],
            "stop_reason": summary["stop_reason"],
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
            "derived_binary_ranking_calibration_prob_sum": overall_bin_cal,
            "per_game_validation": per_game_diag,
        }
        diag_path.write_text(json.dumps(diag, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # --- Cross-Seed Locked 4-Row Evaluation & Comparison A / B Adjudication ---
    swin24_rows, swin24_sha = _load_jsonl_verified(
        Path(ft.SWIN_S24_LOGITS), ft.EXPECTED_SWIN_S24_LOGITS_SHA
    )
    swin25_rows, swin25_sha = _load_jsonl_verified(
        Path(ft.SWIN_S25_LOGITS), ft.EXPECTED_SWIN_S25_LOGITS_SHA
    )
    cnn25_rows, cnn25_sha = _load_jsonl_verified(jsonl_path, cnn_s25_logits_sha)

    # Align by exact video_id order of cnn25_rows and verify 100% identity of IDs, true labels, game groups.
    swin24_map = {r["video_id"]: r for r in swin24_rows}
    swin25_map = {r["video_id"]: r for r in swin25_rows}
    swin24_aligned = []
    swin25_aligned = []
    for r in cnn25_rows:
        vid = r["video_id"]
        r24 = swin24_map[vid]
        r25 = swin25_map[vid]
        for other in (r24, r25):
            assert other["true_class_id"] == r["true_class_id"]
            assert other["true_class"] == r["true_class"]
            assert other["true_binary"] == r["true_binary"]
            assert other["source_group"] == r["source_group"]
        swin24_aligned.append(r24)
        swin25_aligned.append(r25)

    p_swin24 = _softmax_rows(swin24_aligned)
    p_swin25 = _softmax_rows(swin25_aligned)
    p_cnn25 = _softmax_rows(cnn25_rows)

    p_het25 = 0.5 * p_swin25 + 0.5 * p_cnn25
    p_hom = 0.5 * p_swin25 + 0.5 * p_swin24

    m_swin25, pred_swin25 = _eval_probs(p_swin25, cnn25_rows)
    m_cnn25, pred_cnn25 = _eval_probs(p_cnn25, cnn25_rows)
    m_het25, pred_het25 = _eval_probs(p_het25, cnn25_rows)
    m_hom, pred_hom = _eval_probs(p_hom, cnn25_rows)

    # Strip confusion_8x8 from compact table entries (kept in diagnostic/audit if needed)
    def _compact(m):
        return {k: v for k, v in m.items() if k != "confusion_8x8"}

    # Exact preregistered adjudication (unrounded candidate vs registered thresholds)
    comp_a_ce_pass = bool(m_cnn25["ce"] < swin25_exact_ce)
    comp_a_f1_pass = bool(m_cnn25["macro_f1"] >= swin25_exact_f1)
    comp_a_pass = bool(comp_a_ce_pass and comp_a_f1_pass)

    comp_b_ce_pass = bool(m_het25["ce"] < comp_b_ce_thresh)
    comp_b_f1_pass = bool(m_het25["macro_f1"] >= comp_b_f1_thresh)
    comp_b_pass = bool(comp_b_ce_pass and comp_b_f1_pass)

    if comp_a_pass and comp_b_pass:
        overall_verdict = "BOTH_A_AND_B_PASSED: single-model and heterogeneous 50:50 fusion advantages replicated on second seed (s25)."
    elif comp_b_pass:
        overall_verdict = "ONLY_B_PASSED: heterogeneous 50:50 fusion passed on s25; single-model gate A did not pass."
    else:
        overall_verdict = "B_FAILED: heterogeneous 50:50 fusion did not complete dual-seed confirmation."

    # Rescued / Broken 8-class counts
    y_true = [r["true_class_id"] for r in cnn25_rows]
    def _pair_counts(pred_a, pred_b):
        ok_a = [pa == y for pa, y in zip(pred_a, y_true)]
        ok_b = [pb == y for pb, y in zip(pred_b, y_true)]
        return {
            "both_ok": sum(a and b for a, b in zip(ok_a, ok_b)),
            "a_only_rescued": sum(a and not b for a, b in zip(ok_a, ok_b)),
            "b_only_broken": sum(not a and b for a, b in zip(ok_a, ok_b)),
            "both_wrong": sum(not a and not b for a, b in zip(ok_a, ok_b)),
            "net_gain_a_minus_b": sum(a and not b for a, b in zip(ok_a, ok_b))
            - sum(not a and b for a, b in zip(ok_a, ok_b)),
        }

    rescued_vs_broken = {
        "cnn_s25_vs_swin_s25": _pair_counts(pred_cnn25, pred_swin25),
        "het_s25_vs_swin_s25": _pair_counts(pred_het25, pred_swin25),
        "het_s25_vs_cnn_s25": _pair_counts(pred_het25, pred_cnn25),
        "het_s25_vs_hom_dual_swin": _pair_counts(pred_het25, pred_hom),
    }

    # All 8 games paired comparison + exact paired diffs
    games = sorted({r["source_group"] for r in cnn25_rows})
    per_game_comp = {}
    wins_cnn_vs_swin25 = {"ce": 0, "acc8": 0, "f1": 0, "bin": 0}
    wins_het_vs_hom = {"ce": 0, "acc8": 0, "f1": 0, "bin": 0}
    for g in games:
        idx = [i for i, r in enumerate(cnn25_rows) if r["source_group"] == g]
        g_swin25 = _eval_subset(p_swin25, cnn25_rows, idx)
        g_cnn25 = _eval_subset(p_cnn25, cnn25_rows, idx)
        g_het25 = _eval_subset(p_het25, cnn25_rows, idx)
        g_hom = _eval_subset(p_hom, cnn25_rows, idx)

        if g_cnn25["ce"] < g_swin25["ce"]:
            wins_cnn_vs_swin25["ce"] += 1
        if g_cnn25["acc8"] > g_swin25["acc8"]:
            wins_cnn_vs_swin25["acc8"] += 1
        if g_cnn25["macro_f1"] > g_swin25["macro_f1"]:
            wins_cnn_vs_swin25["f1"] += 1
        if g_cnn25["bin_acc"] > g_swin25["bin_acc"]:
            wins_cnn_vs_swin25["bin"] += 1

        if g_het25["ce"] < g_hom["ce"]:
            wins_het_vs_hom["ce"] += 1
        if g_het25["acc8"] > g_hom["acc8"]:
            wins_het_vs_hom["acc8"] += 1
        if g_het25["macro_f1"] > g_hom["macro_f1"]:
            wins_het_vs_hom["f1"] += 1
        if g_het25["bin_acc"] > g_hom["bin_acc"]:
            wins_het_vs_hom["bin"] += 1

        per_game_comp[g] = {
            "n": len(idx),
            "swin_s25_ce": g_swin25["ce"],
            "cnn_s25_ce": g_cnn25["ce"],
            "het_s25_ce": g_het25["ce"],
            "hom_ce": g_hom["ce"],
            "delta_cnn_minus_swin25_ce": g_cnn25["ce"] - g_swin25["ce"],
            "delta_het_minus_hom_ce": g_het25["ce"] - g_hom["ce"],
            "swin_s25_acc8": g_swin25["acc8"],
            "cnn_s25_acc8": g_cnn25["acc8"],
            "het_s25_acc8": g_het25["acc8"],
            "hom_acc8": g_hom["acc8"],
            "delta_cnn_minus_swin25_acc8": g_cnn25["acc8"] - g_swin25["acc8"],
            "delta_het_minus_hom_acc8": g_het25["acc8"] - g_hom["acc8"],
            "swin_s25_f1": g_swin25["macro_f1"],
            "cnn_s25_f1": g_cnn25["macro_f1"],
            "het_s25_f1": g_het25["macro_f1"],
            "hom_f1": g_hom["macro_f1"],
            "delta_cnn_minus_swin25_f1": g_cnn25["macro_f1"] - g_swin25["macro_f1"],
            "delta_het_minus_hom_f1": g_het25["macro_f1"] - g_hom["macro_f1"],
            "swin_s25_bin": g_swin25["bin_acc"],
            "cnn_s25_bin": g_cnn25["bin_acc"],
            "het_s25_bin": g_het25["bin_acc"],
            "hom_bin": g_hom["bin_acc"],
            "delta_cnn_minus_swin25_bin": g_cnn25["bin_acc"] - g_swin25["bin_acc"],
            "delta_het_minus_hom_bin": g_het25["bin_acc"] - g_hom["bin_acc"],
        }

    # Secondary LOGO-8 weighted fusion (strictly secondary; does not substitute for A/B gates)
    logo_probs = np.zeros_like(p_het25)
    fold_cnn_weights = {}
    grid = [round(i * 0.01, 2) for i in range(101)]
    for g in games:
        val_idx = [i for i, r in enumerate(cnn25_rows) if r["source_group"] == g]
        tr_idx = [i for i, r in enumerate(cnn25_rows) if r["source_group"] != g]
        tr_y = np.array([cnn25_rows[i]["true_class_id"] for i in tr_idx])
        best_w = 0.5
        best_ce = float("inf")
        for w in grid:
            p_tr = np.clip(w * p_cnn25[tr_idx] + (1.0 - w) * p_swin25[tr_idx], 1e-12, 1.0)
            c = float(-np.mean(np.log(p_tr[np.arange(len(tr_idx)), tr_y])))
            if c < best_ce:
                best_ce = c
                best_w = w
        fold_cnn_weights[g] = best_w
        logo_probs[val_idx] = best_w * p_cnn25[val_idx] + (1.0 - best_w) * p_swin25[val_idx]
    m_logo, _ = _eval_probs(logo_probs, cnn25_rows)

    # Load s24 locked fusion summary for side-by-side dual-seed comparison
    s24_summary = json.loads(S24_FUSION_SUMMARY.read_text(encoding="utf-8"))
    s24_rows = s24_summary["locked_four_row_comparison"]
    s24_a_pass = (
        s24_rows["r2plus1d_s24_single"]["ce"] < s24_rows["swin_s24_single"]["ce"]
        and s24_rows["r2plus1d_s24_single"]["macro_f1"] >= s24_rows["swin_s24_single"]["macro_f1"]
    )
    s24_b_pass = (
        s24_rows["het_swin24_plus_cnn24_50_50"]["ce"] < 0.634025
        and s24_rows["het_swin24_plus_cnn24_50_50"]["macro_f1"] >= 0.7390
    )

    fusion_summary = {
        "schema": "exp7a_s25_cross_seed_confirmation_fusion_summary_v1",
        "scope": "two_training_seeds_same_8_game_validation_only_zero_test_access",
        "locked_inputs": {
            "cnn_s25_logits_path": str(jsonl_path),
            "cnn_s25_logits_sha256": cnn25_sha,
            "swin_s25_logits_path": str(ft.SWIN_S25_LOGITS),
            "swin_s25_logits_sha256": swin25_sha,
            "swin_s24_logits_path": str(ft.SWIN_S24_LOGITS),
            "swin_s24_logits_sha256": swin24_sha,
            "s24_fusion_summary_path": str(S24_FUSION_SUMMARY),
            "s24_fusion_summary_sha256": hashlib.sha256(S24_FUSION_SUMMARY.read_bytes()).hexdigest(),
            "unique_video_ids_verified": 1547,
            "class_order_verified": CLASSES,
        },
        "locked_four_row_comparison_s25": {
            "swin_s25_single": _compact(m_swin25),
            "r2plus1d_s25_single": _compact(m_cnn25),
            "het_swin25_plus_cnn25_50_50": _compact(m_het25),
            "hom_swin25_plus_swin24_50_50": _compact(m_hom),
        },
        "adjudication_s25": {
            "comparison_A_same_seed_single_model": {
                "candidate": "r2plus1d_s25_single",
                "baseline": "swin_s25_single",
                "candidate_val_ce": m_cnn25["ce"],
                "baseline_val_ce": swin25_exact_ce,
                "delta_val_ce": m_cnn25["ce"] - swin25_exact_ce,
                "ce_passed": comp_a_ce_pass,
                "candidate_macro_f1": m_cnn25["macro_f1"],
                "baseline_macro_f1": swin25_exact_f1,
                "delta_macro_f1": m_cnn25["macro_f1"] - swin25_exact_f1,
                "macro_f1_passed": comp_a_f1_pass,
                "passed": comp_a_pass,
            },
            "comparison_B_primary_50_50_fusion": {
                "candidate": "het_swin25_plus_cnn25_50_50",
                "baseline": "hom_swin25_plus_swin24_50_50",
                "candidate_val_ce": m_het25["ce"],
                "registered_threshold_val_ce_lt": comp_b_ce_thresh,
                "baseline_full_recomputed_val_ce": m_hom["ce"],
                "delta_val_ce_vs_full_baseline": m_het25["ce"] - m_hom["ce"],
                "ce_passed": comp_b_ce_pass,
                "candidate_macro_f1": m_het25["macro_f1"],
                "registered_threshold_macro_f1_ge": comp_b_f1_thresh,
                "baseline_full_recomputed_macro_f1": m_hom["macro_f1"],
                "delta_macro_f1_vs_full_baseline": m_het25["macro_f1"] - m_hom["macro_f1"],
                "macro_f1_passed": comp_b_f1_pass,
                "passed": comp_b_pass,
            },
            "overall_verdict": overall_verdict,
        },
        "dual_seed_side_by_side_ab": {
            "seed20261024": {
                "comparison_A_single_ce_delta": s24_rows["r2plus1d_s24_single"]["ce"]
                - s24_rows["swin_s24_single"]["ce"],
                "comparison_A_single_f1_delta": s24_rows["r2plus1d_s24_single"]["macro_f1"]
                - s24_rows["swin_s24_single"]["macro_f1"],
                "comparison_A_passed": s24_a_pass,
                "comparison_B_het_ce": s24_rows["het_swin24_plus_cnn24_50_50"]["ce"],
                "comparison_B_het_ce_delta_vs_hom": s24_rows["het_swin24_plus_cnn24_50_50"]["ce"]
                - s24_rows["hom_swin24_plus_swin25_50_50"]["ce"],
                "comparison_B_het_f1": s24_rows["het_swin24_plus_cnn24_50_50"]["macro_f1"],
                "comparison_B_het_f1_delta_vs_hom": s24_rows["het_swin24_plus_cnn24_50_50"]["macro_f1"]
                - s24_rows["hom_swin24_plus_swin25_50_50"]["macro_f1"],
                "comparison_B_passed": s24_b_pass,
            },
            "seed20261025": {
                "comparison_A_single_ce_delta": m_cnn25["ce"] - swin25_exact_ce,
                "comparison_A_single_f1_delta": m_cnn25["macro_f1"] - swin25_exact_f1,
                "comparison_A_passed": comp_a_pass,
                "comparison_B_het_ce": m_het25["ce"],
                "comparison_B_het_ce_delta_vs_hom": m_het25["ce"] - m_hom["ce"],
                "comparison_B_het_f1": m_het25["macro_f1"],
                "comparison_B_het_f1_delta_vs_hom": m_het25["macro_f1"] - m_hom["macro_f1"],
                "comparison_B_passed": comp_b_pass,
            },
        },
        "rescued_vs_broken_8c": rescued_vs_broken,
        "per_game_comparison_s25": per_game_comp,
        "wins_cnn_s25_vs_swin_s25_out_of_8": wins_cnn_vs_swin25,
        "wins_het_s25_vs_hom_out_of_8": wins_het_vs_hom,
        "secondary_logo8_weighted_fusion_s25": {
            "note": "Secondary analysis only. Base model checkpoints were selected on full validation; LOGO-8 only isolates fusion weight selection and is NOT independent test performance.",
            "fold_cnn_weights": fold_cnn_weights,
            "metrics": _compact(m_logo),
        },
    }
    fusion_path = OUT_DIR / "fusion_comparison_summary.json"
    fusion_path.write_text(json.dumps(fusion_summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(
        json.dumps(
            {
                "reproduction_check": diag["reproduction_check"],
                "bn3d_best_exact": bn_best_exact,
                "bn3d_final_exact": bn_final_exact,
                "adjudication_s25": fusion_summary["adjudication_s25"],
                "rescued_vs_broken_8c": rescued_vs_broken,
                "wins_cnn_s25_vs_swin_s25_out_of_8": wins_cnn_vs_swin25,
                "wins_het_s25_vs_hom_out_of_8": wins_het_vs_hom,
                "secondary_logo8_ce": m_logo["ce"],
                "secondary_logo8_f1": m_logo["macro_f1"],
            },
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
