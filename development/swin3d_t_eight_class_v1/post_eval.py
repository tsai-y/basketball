"""Read-only post-run validation diagnostic for Swin3D-T 8-class single-head baseline.

Saves per-clip 8-class logits, verifies exact CE and 8x8 confusion match against summary.json,
computes per-game (8 games) metrics, mp0/mp1 shot-type vs Make/Miss decomposition, and derived
binary ties-aware ROC-AUC / AP / Brier / Make-prob 10-bin ECE. Zero training, zero test access.
"""
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import rankdata
from torch.utils.data import DataLoader

from development.adjudicated_input_v1 import adapter as labels
from . import formal_train as ft
from . import model as swin_model

CLASSES = labels.CLASSES
MAKE_INDICES = [1, 3, 5, 7]
MISS_INDICES = [0, 2, 4, 6]
SHOT_TYPE_GROUPS = {"2p": [0, 1], "3p": [2, 3], "ft": [4, 5], "mp": [6, 7]}


def _ap_ties(lab, sc):
    order = np.argsort(-sc, kind="mergesort")
    s = sc[order]
    l = lab[order]
    distinct = np.where(np.diff(s))[0]
    thresh = np.r_[distinct, len(s) - 1]
    tps = np.cumsum(l)[thresh]
    fps = (1 + thresh) - tps
    prec = tps / (tps + fps)
    rec = tps / tps[-1]
    rec_prev = np.r_[0.0, rec[:-1]]
    return float(np.sum((rec - rec_prev) * prec))


def _binary_ranking_calibration(y_bin, p_make):
    y = np.asarray(y_bin, dtype=np.int64)
    p = np.asarray(p_make, dtype=np.float64)
    ranks = rankdata(p, method="average")
    n_pos = int(y.sum())
    n_neg = len(y) - n_pos
    roc_auc = float((ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))
    brier = float(np.mean((p - y) ** 2))
    ece = 0.0
    for b in range(10):
        lo, hi = b / 10.0, (b + 1) / 10.0
        m = (p >= lo) & (p <= hi) if b == 9 else (p >= lo) & (p < hi)
        if m.any():
            ece += float(m.sum() / len(y)) * float(abs(y[m].mean() - p[m].mean()))
    return {
        "roc_auc": roc_auc,
        "ap_make": _ap_ties(y, p),
        "ap_miss": _ap_ties(1 - y, 1 - p),
        "brier_score": brier,
        "ece_10bin": ece,
    }


def _macro_f1(cm):
    k = len(cm)
    f1s = []
    for c in range(k):
        tp = cm[c][c]
        fp = sum(cm[r][c] for r in range(k)) - tp
        fn = sum(cm[c][j] for j in range(k)) - tp
        denom = 2 * tp + fp + fn
        f1s.append((2 * tp / denom) if denom > 0 else 0.0)
    return float(sum(f1s) / k), f1s


def main():
    t0 = time.time()
    run_dir = ft.RUN
    out_dir = ft.CURRENT / "swin3d_t_eight_class_spatial_seed20261024_val_diagnostic_20261202_v1"
    out_dir.mkdir(parents=True, exist_ok=True)

    summary = json.loads((run_dir / "summary.json").read_text())
    ckpt_path = run_dir / "last.pt"
    ckpt_sha = hashlib.sha256(ckpt_path.read_bytes()).hexdigest()
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    model, _ = swin_model.initialized(swin_model.VARIANT, swin_model.SEED)
    model.load_state_dict(ckpt["best_model"], strict=True)
    model.cuda().eval()

    ds = labels.AdjudicatedDataset(source_root="/home/tsai/projects/basketball", split="validation")
    dl = DataLoader(ds, batch_size=1, shuffle=False, num_workers=2, collate_fn=labels.AdjudicatedCollator())

    rows = []
    loss_sum = 0.0
    cm8 = [[0] * 8 for _ in range(8)]
    with torch.no_grad():
        for batch in dl:
            x = batch["tensor"].cuda(non_blocking=True)
            y8 = int(batch["targets"].item())
            yb = int(batch["binary_targets"].item())
            logits = model(x).float().cpu()[0]
            loss_sum += float(F.cross_entropy(logits.unsqueeze(0), torch.tensor([y8])).item())
            probs = F.softmax(logits, dim=0)
            pred8 = int(logits.argmax().item())
            pred_bin_argmax = int(labels.CLASS_TO_BINARY[pred8])
            p_make_sum = float(probs[MAKE_INDICES].sum().item())
            cm8[y8][pred8] += 1
            rec = batch["records"][0]
            rows.append({
                "video_id": rec["video_id"],
                "source_group": rec["source_group"],
                "true_class_id": y8,
                "true_class": CLASSES[y8],
                "true_binary": yb,
                "pred_class_id": pred8,
                "pred_class": CLASSES[pred8],
                "pred_binary_from_8c_argmax": pred_bin_argmax,
                "prob_make_sum": p_make_sum,
                "logits": [float(v) for v in logits.tolist()],
            })

    ce = loss_sum / len(rows)
    ref_val = summary["selected_validation"]
    ce_diff = abs(ce - ref_val["ce"])
    cm_match = cm8 == ref_val["confusion_rows_true_columns_predicted"]
    assert ce_diff < 1e-5, f"CE mismatch: {ce} vs {ref_val['ce']}"
    assert cm_match, "8x8 confusion matrix mismatch"

    # mp0 / mp1 shot-type vs Make/Miss decomposition (requested by Codex!)
    mp_decomp = {}
    for cls_name, cid in (("mp0", 6), ("mp1", 7)):
        sub = [r for r in rows if r["true_class_id"] == cid]
        n = len(sub)
        pred_any_mp = sum(r["pred_class_id"] in (6, 7) for r in sub)
        pred_exact = sum(r["pred_class_id"] == cid for r in sub)
        pred_correct_outcome = sum(r["pred_binary_from_8c_argmax"] == r["true_binary"] for r in sub)
        pred_hist = {CLASSES[c]: sum(r["pred_class_id"] == c for r in sub) for c in range(8)}
        mp_decomp[cls_name] = {
            "count": n,
            "exact_class_hits": pred_exact,
            "any_mp_zone_hits": pred_any_mp,
            "derived_outcome_correct_hits": pred_correct_outcome,
            "pred_distribution": pred_hist,
        }

    # Derived binary ranking & calibration using summed Make probability P(Make) = sum_{c in Make} P(c)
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
        "schema": "swin3d_t_eight_class_val_diagnostic_v1",
        "elapsed_seconds": round(time.time() - t0, 3),
        "scope": {
            "read_only_validation_diagnostic": True,
            "training_updates": 0,
            "test_access": 0,
            "validation_clips": len(rows),
            "validation_games": len(per_game),
            "binary_prob_definition": "sum_of_softmax_probs_over_make_classes_1_3_5_7",
            "per_clip_logits_sha256": hashlib.sha256(jsonl_path.read_bytes()).hexdigest(),
        },
        "run_dir": str(run_dir),
        "seed": swin_model.SEED,
        "best_epoch": summary["best_epoch"],
        "checkpoint_sha256": ckpt_sha,
        "reproduction_check": {
            "ce_recomputed": ce,
            "ce_summary": ref_val["ce"],
            "ce_abs_diff_vs_summary": ce_diff,
            "confusion_8x8_exact_match": cm_match,
        },
        "official_validation": ref_val,
        "mp_decomposition": mp_decomp,
        "derived_binary_ranking_calibration_prob_sum": overall_bin_cal,
        "per_game_validation": per_game,
    }
    (out_dir / "diagnostic.json").write_text(json.dumps(diag, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({
        "reproduction_check": diag["reproduction_check"],
        "mp_decomposition": mp_decomp,
        "derived_binary_cal": overall_bin_cal,
    }, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
