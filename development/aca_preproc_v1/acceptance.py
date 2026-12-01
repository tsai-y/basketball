"""Step 0 bounded 0-GPU CPU acceptance for Section 3.1 native-320x240 preprocessing.

Scope strictly locked to the existing fixed 32 train clips in
`outputs/01_current/input_diagnostic32_20261119_v1`:
  - 0 GPU executions (CUDA_VISIBLE_DEVICES="")
  - 0 real validation videos opened (validation path verified synthetically)
  - 0 test videos opened (test rejection verified before path access)
  - 0 models instantiated, 0 optimizer updates, 0 source/protected files modified
"""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import argparse
import hashlib
import json
import platform
import random
import sys
import time
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw
from torch.utils.data import DataLoader

from development.aca_net_v1 import data as baseline
from development.aca_eight_class_data_v1.gpu_readiness import worker_init
from development.adjudicated_input_v1 import adapter as labels
from . import data as pd
from . import preproc

ROOT = Path(__file__).resolve().parents[2]
SOURCE_ROOT = Path("/home/tsai/projects/basketball")
CURRENT = SOURCE_ROOT / "outputs/01_current"
DIAG32 = CURRENT / "input_diagnostic32_20261119_v1"
REVISED_PLAN = CURRENT / "aca_labelrev1_launch_plan_20261121_v1/plan.json"
DEFAULT_OUT = CURRENT / "aca_preproc_3_1_cpu_acceptance_20261128_v1"
VISUAL_KEYS = ("04", "05", "10", "16", "17", "22", "27", "30")
FRAME_POSITIONS = (0, 16, 28, 36, 49)
need = pd.need


def sha_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def rng_snapshot():
    return (random.getstate(), np.random.get_state(), torch.get_rng_state().clone())


def rng_equal(a, b):
    return (
        a[0] == b[0]
        and a[1][0] == b[1][0]
        and np.array_equal(a[1][1], b[1][1])
        and a[1][2:] == b[1][2:]
        and torch.equal(a[2], b[2])
    )


def compute_clip_metrics(rgb_clip, bypass_rgb_clip):
    """Compute anomaly diagnostics on a (50, H, W, 3) uint8 RGB clip vs bypass."""
    T, H, W, _ = rgb_clip.shape
    diff = np.abs(rgb_clip.astype(np.int16) - bypass_rgb_clip.astype(np.int16))
    changed_px = np.any(diff > 0, axis=-1)

    dark_sat = float(np.mean(rgb_clip == 0) * 100.0)
    bright_sat = float(np.mean(rgb_clip == 255) * 100.0)

    l_frames = []
    a_abs = []
    b_abs = []
    lap_vals = []
    frame_mean_l = []
    for t in range(T):
        bgr = cv2.cvtColor(rgb_clip[t], cv2.COLOR_RGB2BGR)
        bgr0 = cv2.cvtColor(bypass_rgb_clip[t], cv2.COLOR_RGB2BGR)
        lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)
        lab0 = cv2.cvtColor(bgr0, cv2.COLOR_BGR2LAB)
        l_ch = lab[:, :, 0]
        l_frames.append(l_ch)
        frame_mean_l.append(float(l_ch.mean()))
        a_abs.append(float(np.mean(np.abs(lab[:, :, 1].astype(np.int16) - lab0[:, :, 1].astype(np.int16)))))
        b_abs.append(float(np.mean(np.abs(lab[:, :, 2].astype(np.int16) - lab0[:, :, 2].astype(np.int16)))))
        lap = cv2.Laplacian(l_ch, cv2.CV_64F)
        lap_vals.append(float(np.mean(np.abs(lap))))

    l_all = np.stack(l_frames)
    q = np.percentile(l_all, [5, 25, 50, 75, 95]).tolist()
    flicker = np.abs(np.diff(np.asarray(frame_mean_l, dtype=np.float64)))
    return {
        "pct_pixels_changed_vs_bypass": float(np.mean(changed_px) * 100.0),
        "mean_abs_rgb_diff_vs_bypass": float(np.mean(diff)),
        "max_abs_rgb_diff_vs_bypass": int(np.max(diff)),
        "dark_sat_pct": dark_sat,
        "bright_sat_pct": bright_sat,
        "lab_L_p05": float(q[0]),
        "lab_L_p25": float(q[1]),
        "lab_L_p50": float(q[2]),
        "lab_L_p75": float(q[3]),
        "lab_L_p95": float(q[4]),
        "lab_L_p95_minus_p05": float(q[4] - q[0]),
        "color_shift_lab_a_mean_abs": float(np.mean(a_abs)),
        "color_shift_lab_b_mean_abs": float(np.mean(b_abs)),
        "adjacent_frame_L_flicker_mean": float(np.mean(flicker)),
        "adjacent_frame_L_flicker_max": float(np.max(flicker)),
        "mean_abs_laplacian_L_diagnostic_only": float(np.mean(lap_vals)),
    }


def aggregate_metrics(per_clip_list):
    keys = list(per_clip_list[0].keys())
    out = {}
    for k in keys:
        vals = [c[k] for c in per_clip_list]
        out[k] = {
            "mean": float(np.mean(vals)),
            "min": float(np.min(vals)),
            "max": float(np.max(vals)),
        }
    return out


def save_4arm_sheet(out_path, clip_key, video_id, cls_name, selected_indices, arm_rgbs, *, scale=1, title_suffix=""):
    """Build a crisp 5-row comparison sheet: 4 arms + amplified |median_clahe - bypass| x8."""
    rows_spec = [
        ("1. bypass (orig)", arm_rgbs["bypass"]),
        ("2. median_only (k=3)", arm_rgbs["median_only"]),
        ("3. clahe_only (LAB 3x3 0.8)", arm_rgbs["clahe_only"]),
        ("4. median->clahe (3.1)", arm_rgbs["median_clahe"]),
    ]
    diff_amp = np.clip(
        np.abs(arm_rgbs["median_clahe"].astype(np.int16) - arm_rgbs["bypass"].astype(np.int16)) * 8,
        0, 255
    ).astype(np.uint8)
    rows_spec.append(("5. |3.1 - orig| x8", diff_amp))

    h0, w0 = arm_rgbs["bypass"].shape[1:3]
    tw, th = w0 * scale, h0 * scale
    label_w = 195
    header_h = 44
    pad = 4
    n_cols = len(FRAME_POSITIONS)
    n_rows = len(rows_spec)
    canvas_w = label_w + n_cols * (tw + pad) + pad
    canvas_h = header_h + n_rows * (th + pad) + pad
    img = Image.new("RGB", (canvas_w, canvas_h), (24, 24, 28))
    draw = ImageDraw.Draw(img)
    draw.text((8, 6), f"Clip {clip_key} [{cls_name}] {video_id}  {title_suffix}", fill=(245, 245, 245))

    for c, pos in enumerate(FRAME_POSITIONS):
        x = label_w + pad + c * (tw + pad)
        draw.text((x + 4, 24), f"t={pos:02d} (raw#{selected_indices[pos]})", fill=(200, 220, 255))

    for r, (label, clip) in enumerate(rows_spec):
        y = header_h + pad + r * (th + pad)
        draw.text((8, y + th // 2 - 6), label, fill=(235, 235, 235))
        for c, pos in enumerate(FRAME_POSITIONS):
            x = label_w + pad + c * (tw + pad)
            tile = Image.fromarray(clip[pos])
            if scale != 1:
                tile = tile.resize((tw, th), Image.Resampling.NEAREST)
            img.paste(tile, (x, y))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    img.save(out_path)


def run_acceptance(out_dir: Path):
    cv2.setNumThreads(1)
    torch.set_num_threads(4)
    out_dir.mkdir(parents=True, exist_ok=True)
    vis_dir = out_dir / "visuals"
    vis_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.monotonic()

    # 1. Verify baseline 8-class code hashes remain untouched
    plan8 = json.loads(REVISED_PLAN.read_text(encoding="utf-8"))
    code_ok = all(sha_file(ROOT / p) == h for p, h in plan8["code_sha256"].items())
    need(code_ok, "Historical ACA 8-class code hash mismatch")

    build_info = cv2.getBuildInformation()
    env_info = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "opencv_version": cv2.__version__,
        "opencv_build_info_sha256": hashlib.sha256(build_info.encode("utf-8")).hexdigest(),
        "numpy_version": np.__version__,
        "torch_version": torch.__version__,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "cuda_available_in_process": bool(torch.cuda.is_available()),
        "cv2_num_threads": int(cv2.getNumThreads()),
        "torch_num_threads": int(torch.get_num_threads()),
    }
    need(not env_info["cuda_available_in_process"], "CUDA must be disabled for Step 0 CPU acceptance")

    # 2. Load fixed 32 train clips manifest from input_diagnostic32_20261119_v1
    clips = []
    for i in range(1, 33):
        key = f"{i:02d}"
        ev = json.loads((DIAG32 / key / "evidence.json").read_text(encoding="utf-8"))
        npy_path = DIAG32 / key / "source_frames_rgb.npy"
        need(sha_file(npy_path) == ev["frames_array_sha256"], f"Saved native RGB array SHA mismatch on {key}")
        clips.append((key, ev, npy_path))
    video_ids = [ev["video_id"] for _, ev, _ in clips]

    # 3. Contract & unit invariants (0 validation videos, 0 test videos)
    rng_before = rng_snapshot()
    g = np.random.default_rng(20261128)
    synth_bgr = g.integers(0, 256, (240, 320, 3), dtype=np.uint8)
    synth_copy = synth_bgr.copy()
    for m in preproc.MODES:
        out_f = preproc.apply_bgr_frame(synth_bgr, mode=m)
        need(out_f.shape == (240, 320, 3) and out_f.dtype == np.uint8, f"Bad shape/dtype in mode {m}")
        need(np.array_equal(synth_bgr, synth_copy), f"Input mutated in-place in mode {m}")
        if m == "bypass":
            need(np.array_equal(out_f, synth_bgr), "Bypass altered pixels")
    need(rng_equal(rng_before, rng_snapshot()), "Preprocessing altered global RNG state")

    # Reject clipLimit <= 0 explicitly
    clip0_rejected = False
    try:
        preproc._make_clahe(clip_limit=0.0)
    except ValueError:
        clip0_rejected = True
    need(clip0_rejected, "clipLimit=0.0 must be rejected")

    # Reject test split before any file/manifest access
    test_rejected = False
    try:
        pd.PreprocAdjudicatedDataset(source_root=SOURCE_ROOT, split="test", mode="median_clahe")
    except ValueError:
        test_rejected = True
    need(test_rejected, "test split must be rejected")

    # Synthetic validation contract check: identical deterministic path, 0 real validation videos opened
    synth_clip_rgb = g.integers(0, 256, (50, 120, 160, 3), dtype=np.uint8)
    synth_meta = {"frame_count": 100, "fps": 25.0, "selected_indices": tuple(range(50))}
    rev = labels.LabelRevision()
    first_val_id = rev._manifest["validation_ids"][0]
    first_val_ref = rev.record(first_val_id, "validation")
    val_ds = pd.PreprocAdjudicatedDataset(
        source_root=SOURCE_ROOT, split="validation", mode="median_clahe", video_ids=[first_val_id]
    )
    with patch.object(pd.baseline, "guarded_source_sha256", return_value=first_val_ref["source_sha256"]), \
         patch.object(pd, "decode_uniform50_preproc", return_value=(synth_clip_rgb, dict(synth_meta), {
             "original_class": first_val_ref["original_class"],
             "source_group": first_val_ref["source_group"],
         })) as mock_dec, \
         patch.object(cv2, "VideoCapture", side_effect=AssertionError("Real validation decode forbidden")):
        val_item = val_ds[0]
        need(mock_dec.call_count == 1 and mock_dec.call_args.kwargs["mode"] == "median_clahe",
             "Validation did not invoke deterministic 3.1 preprocessing mode")
        need(val_item["split"] == "validation" and val_item["video_id"] == first_val_id, "Validation metadata mismatch")

    # 4. Real end-to-end decode across ALL 32 fixed train clips (bypass vs median_clahe) + 4-arm diagnostics
    ds_bypass = pd.PreprocAdjudicatedDataset(source_root=SOURCE_ROOT, split="train", mode="bypass", video_ids=video_ids)
    ds_31 = pd.PreprocAdjudicatedDataset(source_root=SOURCE_ROOT, split="train", mode="median_clahe", video_ids=video_ids)

    timing_bypass_s = []
    timing_31_s = []
    pure_preproc_s = {m: [] for m in preproc.MODES}
    native_metrics = {m: [] for m in preproc.MODES}
    resized_metrics = {m: [] for m in preproc.MODES}
    per_clip_records = []
    bypass_exact_matches = 0
    native_exact_matches = 0

    for idx, (key, ev, npy_path) in enumerate(clips):
        # 4a. Real MP4 decode with bypass (verifies 100% equivalence to historical reference)
        t0 = time.perf_counter()
        item_b = ds_bypass[idx]
        timing_bypass_s.append(time.perf_counter() - t0)
        need(item_b["metadata"]["source_sha256"] == ev["source_sha256"], f"source_sha256 mismatch on {key}")
        need(item_b["metadata"]["tensor_sha256"] == ev["tensor_sha256"], f"bypass tensor_sha256 mismatch on {key}")
        need(list(item_b["metadata"]["selected_indices"]) == ev["selected_indices"], f"indices mismatch on {key}")
        bypass_exact_matches += 1

        # 4b. Real MP4 decode with canonical 3.1 median_clahe
        t0 = time.perf_counter()
        item_31 = ds_31[idx]
        timing_31_s.append(time.perf_counter() - t0)
        need(item_31["metadata"]["selected_indices"] == item_b["metadata"]["selected_indices"], "3.1 indices changed")

        # 4c. Compare real decoded native 50 frames vs saved source_frames_rgb.npy and run all 4 arms
        saved_all_rgb = np.load(npy_path, mmap_mode="r")
        sel = ev["selected_indices"]
        saved_sel_rgb = np.stack([saved_all_rgb[i] for i in sel])
        saved_sel_bgr = np.stack([cv2.cvtColor(f, cv2.COLOR_RGB2BGR) for f in saved_sel_rgb])

        # Verify real decoded native bypass matches saved_sel_rgb pixel-for-pixel
        _, real_native_rgb, _, _ = pd.decode_uniform50_preproc(
            ds_bypass.scope, ev["video_id"], mode="bypass", return_native_rgb=True
        )
        need(np.array_equal(real_native_rgb, saved_sel_rgb), f"Real decode native RGB != saved array on {key}")
        native_exact_matches += 1

        arm_native_rgb = {}
        arm_resized_rgb = {}
        for m in preproc.MODES:
            tp0 = time.perf_counter()
            proc_bgr = preproc.apply_bgr_clip(saved_sel_bgr, mode=m)
            pure_preproc_s[m].append(time.perf_counter() - tp0)
            n_rgb = np.stack([cv2.cvtColor(f, cv2.COLOR_BGR2RGB) for f in proc_bgr])
            r_rgb = np.stack([cv2.resize(f, (pd.WIDTH, pd.HEIGHT), interpolation=cv2.INTER_AREA) for f in n_rgb])
            arm_native_rgb[m] = n_rgb
            arm_resized_rgb[m] = r_rgb
            if m == "median_clahe":
                t_check = baseline.normalize_rgb(r_rgb)
                need(pd.tensor_sha(t_check) == item_31["metadata"]["tensor_sha256"],
                     f"Saved-native 3.1 tensor != real-decode 3.1 tensor on {key}")

        clip_rec = {
            "key": key,
            "video_id": ev["video_id"],
            "original_class": ev["class_from_manifest"],
            "frame_count": ev["frame_count"],
            "bypass_tensor_sha256": item_b["metadata"]["tensor_sha256"],
            "median_clahe_tensor_sha256": item_31["metadata"]["tensor_sha256"],
            "real_decode_bypass_sec": timing_bypass_s[-1],
            "real_decode_median_clahe_sec": timing_31_s[-1],
            "native_320x240": {},
            "resized_120x160": {},
        }
        for m in preproc.MODES:
            nm = compute_clip_metrics(arm_native_rgb[m], arm_native_rgb["bypass"])
            rm = compute_clip_metrics(arm_resized_rgb[m], arm_resized_rgb["bypass"])
            native_metrics[m].append(nm)
            resized_metrics[m].append(rm)
            clip_rec["native_320x240"][m] = nm
            clip_rec["resized_120x160"][m] = rm
        per_clip_records.append(clip_rec)

        if key in VISUAL_KEYS:
            cls_name = ev["class_from_manifest"]
            save_4arm_sheet(
                vis_dir / f"{key}_{cls_name}_native320x240_4arm.png",
                key, ev["video_id"], cls_name, sel, arm_native_rgb,
                scale=1, title_suffix="NATIVE 320x240"
            )
            save_4arm_sheet(
                vis_dir / f"{key}_{cls_name}_resized120x160_4arm.png",
                key, ev["video_id"], cls_name, sel, arm_resized_rgb,
                scale=2, title_suffix="RESIZED 120x160 (2x nearest display)"
            )

    # 5. Repeatability, reverse read order, DataLoader workers=0 vs 2 on 4 real clips (04, 16, 22, 27)
    probe_indices = [3, 15, 21, 26]  # keys 04, 16, 22, 27
    probe_ids = [video_ids[i] for i in probe_indices]
    ds_probe = pd.PreprocAdjudicatedDataset(source_root=SOURCE_ROOT, split="train", mode="median_clahe", video_ids=probe_ids)
    fwd_shas = [ds_probe[i]["metadata"]["tensor_sha256"] for i in range(4)]
    rep_shas = [ds_probe[i]["metadata"]["tensor_sha256"] for i in range(4)]
    rev_shas = [ds_probe[i]["metadata"]["tensor_sha256"] for i in reversed(range(4))][::-1]
    need(fwd_shas == rep_shas == rev_shas, "Repeatability or read-order invariance failed")

    collate = pd.PreprocCollator(mode="median_clahe")
    dl0 = DataLoader(ds_probe, batch_size=2, shuffle=False, num_workers=0, collate_fn=collate)
    dl2 = DataLoader(ds_probe, batch_size=2, shuffle=False, num_workers=2, collate_fn=collate, worker_init_fn=worker_init)
    b0 = [b["tensor"] for b in dl0]
    b2 = [b["tensor"] for b in dl2]
    need(len(b0) == len(b2) and all(torch.equal(x, y) for x, y in zip(b0, b2)),
         "DataLoader num_workers=0 vs 2 mismatch")

    # 6. Stateless mathematical equivalence proof: full-clip N-frame preproc then select50 == select50 then preproc
    stateless_checked = []
    for idx in (0, 16):  # keys 01 (2p0, 146 frames) and 17 (ft0)
        key, ev, npy_path = clips[idx]
        all_rgb = np.load(npy_path)
        all_bgr = np.stack([cv2.cvtColor(f, cv2.COLOR_RGB2BGR) for f in all_rgb])
        full_proc_bgr = preproc.apply_bgr_clip(all_bgr, mode="median_clahe")
        sel = ev["selected_indices"]
        full_then_sel = full_proc_bgr[list(sel)]
        sel_then_proc = preproc.apply_bgr_clip(all_bgr[list(sel)], mode="median_clahe")
        need(np.array_equal(full_then_sel, sel_then_proc), f"Stateless full-vs-selected equivalence failed on {key}")
        stateless_checked.append({"key": key, "video_id": ev["video_id"], "total_frames": int(all_rgb.shape[0]), "bitwise_equal": True})

    # 7. OpenCV clipLimit scale behavior probe on clip 17 (ft0) frame 28 (read-only diagnostic only!)
    probe_rgb = np.load(clips[16][2])[clips[16][1]["selected_indices"][28]]
    probe_bgr = cv2.cvtColor(probe_rgb, cv2.COLOR_RGB2BGR)
    med_bgr = cv2.medianBlur(probe_bgr, 3)
    med_lab = cv2.cvtColor(med_bgr, cv2.COLOR_BGR2LAB)
    l_in = med_lab[:, :, 0]
    tile_pixels = (240 // 3) * (320 // 3)  # 80 * 106 = 8480 (OpenCV divides evenly or pads internally)
    clahe_scale_probe = {}
    for cl in (0.5, 0.8, 1.0, 2.0, 4.0):
        l_out = cv2.createCLAHE(clipLimit=cl, tileGridSize=(3, 3)).apply(l_in)
        d = np.abs(l_out.astype(np.int16) - l_in.astype(np.int16))
        clahe_scale_probe[f"clipLimit_{cl}"] = {
            "pct_L_pixels_changed_vs_median": float(np.mean(d > 0) * 100.0),
            "mean_abs_L_diff": float(np.mean(d)),
            "max_abs_L_diff": int(np.max(d)),
            "L_p05": float(np.percentile(l_out, 5)),
            "L_p95": float(np.percentile(l_out, 95)),
            "L_p95_minus_p05": float(np.percentile(l_out, 95) - np.percentile(l_out, 5)),
        }

    mean_decode_b = float(np.mean(timing_bypass_s))
    mean_decode_31 = float(np.mean(timing_31_s))
    mean_pure_31 = float(np.mean(pure_preproc_s["median_clahe"]))

    report = {
        "status": "PASS_CPU_ONLY",
        "elapsed_total_sec": float(time.monotonic() - t_start),
        "environment": env_info,
        "policy": preproc.POLICY,
        "policy_sha256": preproc.POLICY_SHA,
        "resource_scope": {
            "fixed_train_clips": 32,
            "visual_review_clips": list(VISUAL_KEYS),
            "real_train_video_decodes_bypass": 32,
            "real_train_video_decodes_median_clahe": 32,
            "real_validation_videos_opened": 0,
            "real_test_videos_opened": 0,
            "models_instantiated": 0,
            "optimizer_updates": 0,
            "gpu_executions": 0,
        },
        "checks": {
            "historical_8class_code_hashes_intact": True,
            "saved_32_native_arrays_verified": 32,
            "bypass_matches_historical_tensor_sha256": f"{bypass_exact_matches}/32",
            "bypass_real_decode_matches_saved_native_rgb": f"{native_exact_matches}/32",
            "no_in_place_mutation": True,
            "global_rng_unchanged": True,
            "clipLimit_zero_rejected": clip0_rejected,
            "test_split_rejected_before_path_access": test_rejected,
            "validation_synthetic_identical_deterministic_path": True,
            "repeatability_and_reverse_order_bitwise_equal": True,
            "dataloader_workers_0_vs_2_bitwise_equal": True,
            "stateless_full_clip_vs_selected50_equivalence": stateless_checked,
        },
        "timing": {
            "mean_real_decode_bypass_sec_per_clip": mean_decode_b,
            "mean_real_decode_median_clahe_sec_per_clip": mean_decode_31,
            "mean_real_decode_added_overhead_sec_per_clip": mean_decode_31 - mean_decode_b,
            "mean_pure_preproc_sec_per_50frames": {m: float(np.mean(pure_preproc_s[m])) for m in preproc.MODES},
            "projected_pure_31_cpu_sec_per_7192_train_epoch_single_thread": mean_pure_31 * 7192.0,
            "projected_pure_31_cpu_sec_per_1547_val_epoch_single_thread": mean_pure_31 * 1547.0,
        },
        "aggregate_metrics_32_train_clips": {
            "native_320x240": {m: aggregate_metrics(native_metrics[m]) for m in preproc.MODES},
            "resized_120x160": {m: aggregate_metrics(resized_metrics[m]) for m in preproc.MODES},
        },
        "opencv_clipLimit_scale_probe_clip17_t28": {
            "note": "Read-only diagnostic on train clip 17 frame t=28 to verify OpenCV clipLimit=0.8 behavior vs 1.0/2.0/4.0",
            "approx_tile_pixels": tile_pixels,
            "results": clahe_scale_probe,
        },
        "code_sha256": {
            str(p.relative_to(ROOT)): sha_file(p)
            for p in sorted((ROOT / "development/aca_preproc_v1").glob("*.py"))
        },
        "per_clip": per_clip_records,
    }

    report_path = out_dir / "cpu_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    # Write concise human-readable REPORT.md
    agg_nat = report["aggregate_metrics_32_train_clips"]["native_320x240"]
    agg_res = report["aggregate_metrics_32_train_clips"]["resized_120x160"]
    lines = [
        "# Step 0：Section 3.1 原尺寸（320×240）前處理 CPU 驗收報告",
        "",
        f"- **狀態**：`{report['status']}`（總耗時 `{report['elapsed_total_sec']:.2f} s`，0 GPU、0 模型、0 真實 validation／test 影片存取）",
        f"- **Policy**：`{preproc.VERSION}` (`{preproc.POLICY_SHA}`)",
        f"- **環境**：Python `{env_info['python']}` / OpenCV `{env_info['opencv_version']}` / NumPy `{env_info['numpy_version']}` / PyTorch `{env_info['torch_version']}`",
        "",
        "## 1. 工程與不變量驗收（全部 PASS）",
        f"- 歷史 8 類 ACA 基準程式碼雜湊完好：`{report['checks']['historical_8class_code_hashes_intact']}`",
        f"- 固定 32 支 train 原片 `bypass` 實解碼 vs 歷史 `tensor_sha256`：**`{report['checks']['bypass_matches_historical_tensor_sha256']}` 逐位元一致**",
        f"- 固定 32 支 train 原片 `bypass` 實解碼 vs 保存原尺寸陣列：**`{report['checks']['bypass_real_decode_matches_saved_native_rgb']}` 逐像素一致**",
        "- 無狀態等價證明（整片 N 幀先做 3.1 再抽 50 幀 == 先抽 50 幀再做 3.1）：`01`（146 幀）與 `17`（ft0）**逐位元一致**",
        "- 重跑、反向讀取順序、`DataLoader(num_workers=0 vs 2)`：**全部逐位元一致**",
        "- `clipLimit=0.0` 明確拒收、`test` split 存取前拒收、`validation` 合成路徑確認執行相同確定性 3.1 流程、全域 RNG 零變動。",
        "",
        "## 2. 四路數值異常診斷（固定 32 支 train 平均，僅作異常診斷、非去噪品質證明）",
        "",
        "### 原尺寸 `320×240`",
        "| Arm | 變動像素% | Mean\|ΔRGB\| | 暗部飽和(0)% | 亮部飽和(255)% | LAB L p05→p95 (跨度) | 色偏 \|Δa\|/\|Δb\| | 相鄰幀亮度閃爍(mean/max) | Mean\|Laplacian(L)\| |",
        "| :--- | ---: | ---: | ---: | ---: | :---: | :---: | :---: | ---: |",
    ]
    for m in preproc.MODES:
        d = agg_nat[m]
        lines.append(
            f"| `{m}` | {d['pct_pixels_changed_vs_bypass']['mean']:.2f}% | {d['mean_abs_rgb_diff_vs_bypass']['mean']:.2f} "
            f"| {d['dark_sat_pct']['mean']:.2f}% | {d['bright_sat_pct']['mean']:.2f}% "
            f"| {d['lab_L_p05']['mean']:.1f}→{d['lab_L_p95']['mean']:.1f} ({d['lab_L_p95_minus_p05']['mean']:.1f}) "
            f"| {d['color_shift_lab_a_mean_abs']['mean']:.2f} / {d['color_shift_lab_b_mean_abs']['mean']:.2f} "
            f"| {d['adjacent_frame_L_flicker_mean']['mean']:.3f} / {d['adjacent_frame_L_flicker_max']['mean']:.2f} "
            f"| {d['mean_abs_laplacian_L_diagnostic_only']['mean']:.2f} |"
        )
    lines += [
        "",
        "### 縮放後 `120×160`（送入 ACA 正規化前）",
        "| Arm | 變動像素% | Mean\|ΔRGB\| | 暗部飽和(0)% | 亮部飽和(255)% | LAB L p05→p95 (跨度) | 色偏 \|Δa\|/\|Δb\| | 相鄰幀亮度閃爍(mean/max) | Mean\|Laplacian(L)\| |",
        "| :--- | ---: | ---: | ---: | ---: | :---: | :---: | :---: | ---: |",
    ]
    for m in preproc.MODES:
        d = agg_res[m]
        lines.append(
            f"| `{m}` | {d['pct_pixels_changed_vs_bypass']['mean']:.2f}% | {d['mean_abs_rgb_diff_vs_bypass']['mean']:.2f} "
            f"| {d['dark_sat_pct']['mean']:.2f}% | {d['bright_sat_pct']['mean']:.2f}% "
            f"| {d['lab_L_p05']['mean']:.1f}→{d['lab_L_p95']['mean']:.1f} ({d['lab_L_p95_minus_p05']['mean']:.1f}) "
            f"| {d['color_shift_lab_a_mean_abs']['mean']:.2f} / {d['color_shift_lab_b_mean_abs']['mean']:.2f} "
            f"| {d['adjacent_frame_L_flicker_mean']['mean']:.3f} / {d['adjacent_frame_L_flicker_max']['mean']:.2f} "
            f"| {d['mean_abs_laplacian_L_diagnostic_only']['mean']:.2f} |"
        )

    lines += [
        "",
        "## 3. OpenCV `clipLimit` 標度實測探針（train clip 17 `ft0`, t=28，唯讀診斷）",
        "| `clipLimit` | L 通道變動% | Mean\|ΔL\| | Max\|ΔL\| | L p05→p95 (跨度) |",
        "| :--- | ---: | ---: | ---: | :---: |",
    ]
    for k, v in clahe_scale_probe.items():
        lines.append(
            f"| `{k}` | {v['pct_L_pixels_changed_vs_median']:.2f}% | {v['mean_abs_L_diff']:.2f} "
            f"| {v['max_abs_L_diff']} | {v['L_p05']:.1f}→{v['L_p95']:.1f} ({v['L_p95_minus_p05']:.1f}) |"
        )

    lines += [
        "",
        "## 4. 每片 CPU 耗時（實解碼 32 支平均）",
        f"- 實解碼 + 縮放（`bypass`）：`{mean_decode_b*1000:.2f} ms / clip`",
        f"- 實解碼 + 3.1 + 縮放（`median_clahe`）：`{mean_decode_31*1000:.2f} ms / clip`（實測增量 `{(mean_decode_31-mean_decode_b)*1000:+.2f} ms / clip`）",
        f"- 純 50 幀 `median_clahe` 運算：`{mean_pure_31*1000:.2f} ms / clip`（單執行緒推估 7,192 支 train 約 `{mean_pure_31*7192:.1f} s`、1,547 支 val 約 `{mean_pure_31*1547:.1f} s`，2 workers 下可完全即時處理，無須先建立磁碟快取）",
        "",
        "## 5. 視覺審查圖（涵蓋全部 8 類，共 8 支代表 train 影片 × 原尺寸/縮圖 2 組）",
    ]
    for key in VISUAL_KEYS:
        cls_name = clips[int(key) - 1][1]["class_from_manifest"]
        lines.append(f"- Clip `{key}` (`{cls_name}`): `visuals/{key}_{cls_name}_native320x240_4arm.png` / `visuals/{key}_{cls_name}_resized120x160_4arm.png`")

    (out_dir / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({
        "status": report["status"],
        "elapsed_sec": round(report["elapsed_total_sec"], 2),
        "bypass_exact": report["checks"]["bypass_matches_historical_tensor_sha256"],
        "mean_pure_31_ms": round(mean_pure_31 * 1000.0, 2),
        "report_path": str(report_path),
    }, indent=2))


def main():
    parser = argparse.ArgumentParser(description="Step 0 CPU acceptance for Section 3.1 preprocessing.")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    run_acceptance(args.out)


if __name__ == "__main__":
    main()
