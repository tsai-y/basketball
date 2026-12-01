"""Section 3.2 Step 1 Bounded Audit: 32 Fixed Train Clips (<= 4,909 Real Frames).

Strictly executes:
  - Stage A: Raw YOLOv8n detection (person candidates [cls=0] & sports_ball [cls=32])
  - Stage B: Person-candidate-only ByteTrack + deterministic shot-cut reset
  - Stage C/D outputs: 32 native visual contact sheets + pending manual review template
    (explicitly marked PENDING_HUMAN_REVIEW; NO automated target-shooter/ROI acceptance,
    NO ACA integration, NO validation/test access, NO automatic retries).

Controls model forward calls directly via `DetectionModel` in `eval()` + `torch.no_grad()`
(ZERO hidden `AutoBackend.warmup()` calls; exactly 1 synthetic zero-tensor warmup forward
+ exactly 4,909 real video forwards = 4,910 total forwards).
"""
import gc
import json
import os
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import ultralytics
from PIL import Image, ImageDraw
from ultralytics import YOLO

from development.aca_eight_class_data_v1.gpu_readiness import configure
from development.aca_spatial_pair_v1 import formal_train as gpu_policy_mod
from . import core

ROOT = core.ROOT
OUT_DIR = core.CURRENT / "section_3_2_step1_ab_audit_20261201_v1"
SYNTH_REPORT = core.CURRENT / "section_3_2_step1_synthetic_check_20261201_v1/synthetic_report.json"
need = core.need


def _det_tensor_to_records(det_nx6):
    recs = []
    for row in det_nx6.tolist():
        x1, y1, x2, y2, conf, cls_id = row
        recs.append({
            "xyxy": [round(x1, 3), round(y1, 3), round(x2, 3), round(y2, 3)],
            "conf": round(conf, 6),
            "cls": int(round(cls_id)),
        })
    return recs


def _render_clip_contact_sheet(out_path: Path, clip_meta, frames_bgr, frame_records):
    """Render 6 evenly spaced native 320x240 frames with person tracks, raw ball boxes, and reset flags."""
    n = len(frames_bgr)
    sample_idx = [int(round(i * (n - 1) / 5)) for i in range(6)]
    tw, th = 320, 240
    cols, rows = 3, 2
    pad = 6
    header_h = 46
    canvas = Image.new("RGB", (cols * (tw + pad) + pad, header_h + rows * (th + 20 + pad) + pad), (22, 22, 26))
    draw = ImageDraw.Draw(canvas)
    title = (
        f"Clip {clip_meta['key']} [orig:{clip_meta['original_class']} / eff:{clip_meta['effective_class_labelrev1']}] "
        f"{clip_meta['video_id']} | prior_out={clip_meta['prior_outcome_status']}"
    )
    legend = "GREEN=person track (seg:tid) | ORANGE=ball>=0.25 | YELLOW=ball[0.10,0.25) | RED=reset segment"
    draw.text((8, 6), title, fill=(245, 245, 245))
    draw.text((8, 24), legend, fill=(195, 215, 240))

    for slot, fi in enumerate(sample_idx):
        r, c = divmod(slot, cols)
        x0 = pad + c * (tw + pad)
        y0 = header_h + pad + r * (th + 20 + pad)
        rec = frame_records[fi]
        vis_bgr = frames_bgr[fi].copy()

        # Draw raw person boxes (thin gray) first, then tracked person boxes (green)
        for p in rec["raw_person_boxes"]:
            bx1, by1, bx2, by2 = [int(round(v)) for v in p["xyxy"]]
            cv2.rectangle(vis_bgr, (bx1, by1), (bx2, by2), (140, 140, 140), 1)
        for tr in rec["person_tracks"]:
            bx1, by1, bx2, by2 = [int(round(v)) for v in tr["xyxy"]]
            cv2.rectangle(vis_bgr, (bx1, by1), (bx2, by2), (40, 220, 40), 1)
            tag = f"s{tr['segment_idx']}:{tr['local_track_id']}"
            cv2.putText(vis_bgr, tag, (bx1, max(10, by1 - 2)), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (40, 240, 40), 1, cv2.LINE_AA)
        # Draw raw sports_ball boxes (orange >=0.25, yellow [0.10,0.25))
        for b in rec["raw_ball_boxes"]:
            bx1, by1, bx2, by2 = [int(round(v)) for v in b["xyxy"]]
            color = (0, 140, 255) if b["conf"] >= core.CONF_HIGH else (0, 235, 255)
            cv2.rectangle(vis_bgr, (bx1, by1), (bx2, by2), color, 2)
            cv2.putText(vis_bgr, f"b{b['conf']:.2f}", (bx1, max(10, by1 - 2)), cv2.FONT_HERSHEY_SIMPLEX, 0.34, color, 1, cv2.LINE_AA)

        vis_rgb = cv2.cvtColor(vis_bgr, cv2.COLOR_BGR2RGB)
        canvas.paste(Image.fromarray(vis_rgb), (x0, y0 + 18))
        n_b25 = sum(1 for b in rec["raw_ball_boxes"] if b["conf"] >= core.CONF_HIGH)
        sub = f"f={fi:03d}/{n-1} seg={rec['segment_idx']} trk={len(rec['person_tracks'])} b25={n_b25}"
        if rec["tracker_reset_before_frame"]:
            sub += " [RESET]"
        color_txt = (255, 110, 110) if rec["tracker_reset_before_frame"] else (220, 225, 235)
        draw.text((x0 + 2, y0 + 2), sub, fill=color_txt)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)


def run_step1(out_dir: Path = OUT_DIR):
    t_all = time.monotonic()
    need(os.environ.get("CUBLAS_WORKSPACE_CONFIG") == ":4096:8",
         "Set CUBLAS_WORKSPACE_CONFIG=:4096:8 before starting Python")
    need(SYNTH_REPORT.is_file(), "Missing 0-model synthetic check prerequisite")
    synth = json.loads(SYNTH_REPORT.read_text(encoding="utf-8"))
    need(synth["status"] == "PASS_SYNTHETIC_NO_MODEL", "Synthetic check did not pass")
    cur_code_hashes = core.package_code_hashes()
    need(synth["code_sha256"] == cur_code_hashes, "Package source changed after synthetic check")

    # Idle GPU check using Codex-audited desktop policy + deterministic FP32
    gpu_policy = gpu_policy_mod.make_gpu_policy()
    observed_gpu_procs = gpu_policy_mod.assert_idle_gpu(gpu_policy)
    configure()
    need(torch.cuda.is_available(), "CUDA required for Step 1 GPU audit")
    need(not torch.backends.cuda.matmul.allow_tf32 and not torch.backends.cudnn.allow_tf32, "TF32 must be off")
    need(torch.are_deterministic_algorithms_enabled(), "Deterministic algorithms must be on")
    cv2.setNumThreads(1)
    torch.set_num_threads(4)

    # Verify weight file size & SHA-256 BEFORE loading (zero auto-download)
    w_info = core.verify_weight_file()

    # Prepare output directory & pre-inference atomic frame ledger
    out_dir.mkdir(parents=True, exist_ok=True)
    per_clip_dir = out_dir / "per_clip"
    vis_dir = out_dir / "visuals"
    per_clip_dir.mkdir(parents=True, exist_ok=True)
    vis_dir.mkdir(parents=True, exist_ok=True)
    ledger = core.PreReserveFrameLedger(out_dir / "step1_inference_ledger.json")
    need(ledger.data["reserved_real_frames"] == 0, "Step 1 requires a fresh 0-frame ledger")

    # Load DetectionModel directly (NO BasePredictor / NO hidden AutoBackend.warmup!)
    yolo_wrapper = YOLO(str(core.WEIGHT_PATH), task="detect")
    det_model = yolo_wrapper.model.to("cuda").float().eval()
    for p in det_model.parameters():
        p.requires_grad_(False)
    del yolo_wrapper

    forward_counts = {"synthetic_warmup": 0, "real_video": 0}
    forward_mode = {"kind": None}
    orig_forward = det_model.forward

    def counted_forward(x, *args, **kwargs):
        need(not det_model.training, "Model must remain in eval() mode")
        need(not torch.is_grad_enabled(), "Gradients must be disabled during inference")
        need(not kwargs.get("augment", False), "augment=True is forbidden")
        kind = forward_mode["kind"]
        need(kind in ("synthetic_warmup", "real_video"), "Untracked forward call forbidden")
        forward_counts[kind] += 1
        if kind == "synthetic_warmup":
            need(forward_counts["synthetic_warmup"] <= core.MAX_SYNTHETIC_WARMUP_FORWARDS,
                 "Exceeded synthetic warmup cap (1)")
        else:
            need(forward_counts["real_video"] <= core.HARD_CAP_REAL_FRAMES,
                 "Exceeded real-frame forward cap (4,909)")
        return orig_forward(x, *args, **kwargs)

    det_model.forward = counted_forward

    # Exactly 1 controlled synthetic zero-tensor warmup forward (0 real video frames!)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    ledger.record_synthetic_warmup()
    with torch.no_grad():
        forward_mode["kind"] = "synthetic_warmup"
        _ = det_model(torch.zeros((1, 3, *core.IMGSZ), dtype=torch.float32, device="cuda"))
        torch.cuda.synchronize()
        forward_mode["kind"] = None

    scope = core.Fixed32TrainScope()
    per_clip_summaries = []
    cd_review_rows = []
    seen_clip_frame_pairs = set()

    total_frames = 0
    total_frames_with_person = 0
    total_frames_zero_person = 0
    total_raw_person_boxes = 0
    total_tracked_person_boxes = 0
    total_unassociated_person_boxes = 0
    total_frames_ball_010 = 0
    total_frames_ball_025 = 0
    total_raw_ball_010 = 0
    total_raw_ball_025 = 0
    total_tracker_resets = 0
    clip_times_sec = []

    for clip_meta in scope.clips:
        key = clip_meta["key"]
        vid = clip_meta["video_id"]
        n_frames = clip_meta["frame_count"]

        # Pre-reserve entire clip frame budget BEFORE decoding/inference (no refund on failure)
        ledger.reserve_clip(key, vid, n_frames)
        done_in_clip = 0
        try:
            t_clip = time.perf_counter()
            frames_bgr, source_sha = core.decode_full_native_clip(scope, clip_meta)
            tracker = core.make_person_tracker()
            segment_idx = 0
            frame_records = []
            distinct_global_ids = set()
            track_lifespans = {}
            clip_resets = []
            clip_zero_person = 0
            clip_raw_p = 0
            clip_trk_p = 0
            clip_ball_010_frames = 0
            clip_ball_025_frames = 0
            clip_raw_b010 = 0
            clip_raw_b025 = 0

            with torch.no_grad():
                for fi, bgr in enumerate(frames_bgr):
                    need((key, fi) not in seen_clip_frame_pairs, f"Duplicate frame ({key}, {fi})")
                    seen_clip_frame_pairs.add((key, fi))

                    # Shot-cut check & tracker reset BEFORE updating tracker on frame fi
                    reset_triggered = False
                    hsv_correl, norm_l1, reset_reasons = None, None, []
                    if fi >= 1:
                        reset_triggered, hsv_correl, norm_l1, reset_reasons = core.detect_shot_cut(frames_bgr[fi - 1], bgr)
                        if reset_triggered:
                            segment_idx += 1
                            tracker = core.make_person_tracker()
                            clip_resets.append({
                                "frame_index": fi,
                                "new_segment_idx": segment_idx,
                                "hsv_correl": round(hsv_correl, 6),
                                "norm_l1": round(norm_l1, 6),
                                "reasons": reset_reasons,
                            })

                    x = core.preprocess_native_bgr(bgr).to("cuda", non_blocking=False)
                    forward_mode["kind"] = "real_video"
                    raw_preds = det_model(x)
                    forward_mode["kind"] = None
                    person_det, ball_det = core.postprocess_raw_preds(raw_preds)

                    # Feed ONLY cls=0 into BYTETracker on EVERY frame (including 0-person frames!)
                    tracks = core.update_person_tracker(
                        tracker, person_det, bgr, clip_key=key, segment_idx=segment_idx
                    )
                    done_in_clip += 1

                    n_raw_p = int(person_det.shape[0])
                    n_trk_p = len(tracks)
                    if n_raw_p == 0:
                        clip_zero_person += 1
                    clip_raw_p += n_raw_p
                    clip_trk_p += n_trk_p
                    for tr in tracks:
                        gid = tr["global_track_id"]
                        distinct_global_ids.add(gid)
                        track_lifespans[gid] = track_lifespans.get(gid, 0) + 1

                    ball_recs = _det_tensor_to_records(ball_det)
                    n_b010 = len(ball_recs)
                    n_b025 = sum(1 for b in ball_recs if b["conf"] >= core.CONF_HIGH)
                    clip_raw_b010 += n_b010
                    clip_raw_b025 += n_b025
                    if n_b010 > 0:
                        clip_ball_010_frames += 1
                    if n_b025 > 0:
                        clip_ball_025_frames += 1

                    frame_records.append({
                        "frame_index": fi,
                        "segment_idx": segment_idx,
                        "tracker_reset_before_frame": reset_triggered,
                        "shot_cut_hsv_correl": None if hsv_correl is None else round(hsv_correl, 6),
                        "shot_cut_norm_l1": None if norm_l1 is None else round(norm_l1, 6),
                        "shot_cut_reasons": reset_reasons,
                        "raw_person_boxes": _det_tensor_to_records(person_det),
                        "raw_ball_boxes": ball_recs,
                        "person_tracks": tracks,
                    })

            clip_elapsed = time.perf_counter() - t_clip
            clip_times_sec.append(clip_elapsed)
            ledger.complete_clip(key, done_in_clip)

            # Save full per-clip raw detections & tracks
            core.atomic_json(per_clip_dir / f"{key}_ab_audit.json", {
                "clip": clip_meta,
                "source_sha256_verified": source_sha,
                "resets": clip_resets,
                "frames": frame_records,
            })
            # Render 6-frame visual contact sheet for manual C/D inspection
            vis_rel = f"visuals/{key}_{clip_meta['original_class']}_audit_sheet.png"
            _render_clip_contact_sheet(out_dir / vis_rel, clip_meta, frames_bgr, frame_records)

            unassoc = max(0, clip_raw_p - clip_trk_p)
            lifespans = list(track_lifespans.values())
            csum = {
                "key": key,
                "video_id": vid,
                "original_class": clip_meta["original_class"],
                "effective_class_labelrev1": clip_meta["effective_class_labelrev1"],
                "prior_outcome_status": clip_meta["prior_outcome_status"],
                "prior_label_assessment": clip_meta["prior_label_assessment"],
                "prior_flags": clip_meta["prior_flags"],
                "frame_count": n_frames,
                "elapsed_sec": round(clip_elapsed, 3),
                "ms_per_frame": round(clip_elapsed * 1000.0 / n_frames, 2),
                "person_frames_with_det": n_frames - clip_zero_person,
                "person_frames_zero_det": clip_zero_person,
                "person_frame_coverage_pct": round((n_frames - clip_zero_person) * 100.0 / n_frames, 2),
                "raw_person_boxes_total": clip_raw_p,
                "mean_person_boxes_per_frame": round(clip_raw_p / n_frames, 2),
                "tracked_person_boxes_total": clip_trk_p,
                "unassociated_person_boxes": unassoc,
                "unassociated_person_boxes_pct": round(unassoc * 100.0 / clip_raw_p, 2) if clip_raw_p else 0.0,
                "distinct_person_global_track_ids": len(distinct_global_ids),
                "track_lifespan_median_frames": float(np.median(lifespans)) if lifespans else 0.0,
                "track_lifespan_max_frames": int(max(lifespans)) if lifespans else 0,
                "tracker_resets_count": len(clip_resets),
                "ball_frames_conf_ge_010": clip_ball_010_frames,
                "ball_box_presence_pct_conf_ge_010": round(clip_ball_010_frames * 100.0 / n_frames, 2),
                "ball_frames_conf_ge_025": clip_ball_025_frames,
                "ball_box_presence_pct_conf_ge_025": round(clip_ball_025_frames * 100.0 / n_frames, 2),
                "raw_ball_boxes_conf_ge_010": clip_raw_b010,
                "raw_ball_boxes_conf_ge_025": clip_raw_b025,
                "visual_sheet": vis_rel,
            }
            per_clip_summaries.append(csum)

            total_frames += n_frames
            total_frames_with_person += (n_frames - clip_zero_person)
            total_frames_zero_person += clip_zero_person
            total_raw_person_boxes += clip_raw_p
            total_tracked_person_boxes += clip_trk_p
            total_unassociated_person_boxes += unassoc
            total_frames_ball_010 += clip_ball_010_frames
            total_frames_ball_025 += clip_ball_025_frames
            total_raw_ball_010 += clip_raw_b010
            total_raw_ball_025 += clip_raw_b025
            total_tracker_resets += len(clip_resets)

            is_prior_supported = clip_meta["prior_outcome_status"] in ("make_supported", "miss_supported")
            cd_review_rows.append({
                "key": key,
                "video_id": vid,
                "original_class": clip_meta["original_class"],
                "effective_class_labelrev1": clip_meta["effective_class_labelrev1"],
                "prior_outcome_status": clip_meta["prior_outcome_status"],
                "prior_result_stratum": "prior_supported_result_N18" if is_prior_supported else "prior_unknown_result_N14",
                "visual_sheet": vis_rel,
                "stage_c_human_target_identifiability": "pending",  # allowed: identifiable | unknown | unevaluable
                "stage_c_notes": "",
                "stage_d_evidence_preservation_audit_only_no_roi_rule_locked": {
                    "ball_visible_in_sheet": "pending",      # allowed: preserved | lost | unevaluable
                    "rim_visible_in_sheet": "pending",       # allowed: preserved | lost | unevaluable
                    "outcome_visible_in_sheet": "pending",   # allowed: preserved | lost | unevaluable
                    "notes": "",
                },
            })

            del frames_bgr, frame_records
            gc.collect()
        except BaseException as exc:
            forward_mode["kind"] = None
            ledger.fail_clip(key, done_in_clip, f"{type(exc).__name__}: {exc}")
            raise

    peak_alloc_mib = round(torch.cuda.max_memory_allocated() / (1024 ** 2), 2)
    peak_resv_mib = round(torch.cuda.max_memory_reserved() / (1024 ** 2), 2)
    del det_model
    gc.collect()
    torch.cuda.empty_cache()

    # Final ledger completeness invariants
    need(
        ledger.data["reserved_real_frames"] == core.PLANNED_REAL_FRAMES
        and ledger.data["completed_real_frames"] == core.PLANNED_REAL_FRAMES
        and ledger.data["failed_or_uncertain_real_frames"] == 0
        and len(seen_clip_frame_pairs) == core.PLANNED_REAL_FRAMES
        and forward_counts["synthetic_warmup"] == 1
        and forward_counts["real_video"] == core.PLANNED_REAL_FRAMES,
        f"Incomplete ledger or forward counts: ledger={ledger.data}, forwards={forward_counts}",
    )

    ball_pct_010 = round(total_frames_ball_010 * 100.0 / total_frames, 2)
    ball_pct_025 = round(total_frames_ball_025 * 100.0 / total_frames, 2)
    distinct_counts = [c["distinct_person_global_track_ids"] for c in per_clip_summaries]
    reset_counts = [c["tracker_resets_count"] for c in per_clip_summaries]
    mean_clip_sec = float(np.mean(clip_times_sec))

    def _strat_summary(subset):
        f_tot = sum(c["frame_count"] for c in subset)
        b10 = sum(c["ball_frames_conf_ge_010"] for c in subset)
        b25 = sum(c["ball_frames_conf_ge_025"] for c in subset)
        pf = sum(c["person_frames_with_det"] for c in subset)
        return {
            "clips": len(subset),
            "frames": f_tot,
            "person_frame_coverage_pct": round(pf * 100.0 / f_tot, 2),
            "ball_box_presence_pct_conf_ge_010": round(b10 * 100.0 / f_tot, 2),
            "ball_box_presence_pct_conf_ge_025": round(b25 * 100.0 / f_tot, 2),
            "median_distinct_person_global_track_ids": float(np.median([c["distinct_person_global_track_ids"] for c in subset])),
            "total_tracker_resets": int(sum(c["tracker_resets_count"] for c in subset)),
        }

    sup_clips = [c for c in per_clip_summaries if c["prior_outcome_status"] in ("make_supported", "miss_supported")]
    unk_clips = [c for c in per_clip_summaries if c["prior_outcome_status"] not in ("make_supported", "miss_supported")]

    summary = {
        "status": "COMPLETED_AB_AUDIT_CD_MANUAL_REVIEW_PENDING",
        "manual_review_status": "PENDING_HUMAN_REVIEW",
        "aca_integration_authorized": False,
        "at_taiwan": core.now_taiwan(),
        "elapsed_total_sec": round(time.monotonic() - t_all, 2),
        "environment": {
            "ultralytics_version": ultralytics.__version__,
            "torch_version": str(torch.__version__),
            "opencv_version": cv2.__version__,
            "fp32_tf32_off_deterministic_on": True,
            "idle_gpu_processes_at_start": observed_gpu_procs,
        },
        "weight_verified": w_info,
        "synthetic_check_prerequisite": {
            "path": str(SYNTH_REPORT),
            "sha256": core.sha_file(SYNTH_REPORT),
        },
        "ledger_and_forward_audit": {
            "planned_real_frames": core.PLANNED_REAL_FRAMES,
            "reserved_real_frames": ledger.data["reserved_real_frames"],
            "completed_real_frames": ledger.data["completed_real_frames"],
            "failed_or_uncertain_real_frames": ledger.data["failed_or_uncertain_real_frames"],
            "unique_clip_frame_pairs": len(seen_clip_frame_pairs),
            "synthetic_warmup_forwards": forward_counts["synthetic_warmup"],
            "real_video_forwards": forward_counts["real_video"],
            "total_model_forwards": forward_counts["synthetic_warmup"] + forward_counts["real_video"],
            "real_validation_videos_opened": 0,
            "real_test_videos_opened": 0,
            "automatic_retries": 0,
        },
        "stage_a_detection_all_32_clips": {
            "clips": 32,
            "total_frames": total_frames,
            "person_frames_with_det": total_frames_with_person,
            "person_frames_zero_det": total_frames_zero_person,
            "person_frame_coverage_pct": round(total_frames_with_person * 100.0 / total_frames, 2),
            "raw_person_boxes_total": total_raw_person_boxes,
            "mean_person_boxes_per_frame": round(total_raw_person_boxes / total_frames, 2),
            "sports_ball_frames_conf_ge_010": total_frames_ball_010,
            "sports_ball_box_presence_pct_conf_ge_010": ball_pct_010,
            "sports_ball_frames_conf_ge_025": total_frames_ball_025,
            "sports_ball_box_presence_pct_conf_ge_025": ball_pct_025,
            "sports_ball_raw_boxes_conf_ge_010": total_raw_ball_010,
            "sports_ball_raw_boxes_conf_ge_025": total_raw_ball_025,
            "ball_presence_caveat": "Box presence rate is NOT ball recall and may include false positives (crowd/logos/scoreboard/glare).",
            "exploratory_15pct_gate_fixed_at_conf_ge_025": {
                "threshold_pct": 15.0,
                "observed_pct_conf_ge_025": ball_pct_025,
                "met_exploratory_threshold": ball_pct_025 >= 15.0,
                "scoped_note": "Exploratory gate only; failing concludes '本候選暫不接入 ACA', passing does NOT authorize ACA integration.",
            },
        },
        "stage_b_person_tracking_all_32_clips": {
            "class_isolated_person_only_bytetrack": True,
            "tracked_person_boxes_total": total_tracked_person_boxes,
            "unassociated_person_boxes_total": total_unassociated_person_boxes,
            "unassociated_person_boxes_pct": round(total_unassociated_person_boxes * 100.0 / total_raw_person_boxes, 2) if total_raw_person_boxes else 0.0,
            "distinct_person_global_track_ids_per_clip": {
                "min": int(min(distinct_counts)),
                "median": float(np.median(distinct_counts)),
                "max": int(max(distinct_counts)),
            },
            "tracker_resets_total": total_tracker_resets,
            "tracker_resets_per_clip": {
                "min": int(min(reset_counts)),
                "median": float(np.median(reset_counts)),
                "max": int(max(reset_counts)),
                "clips_with_ge_1_reset": int(sum(1 for c in reset_counts if c >= 1)),
            },
            "reset_caveat": "Tracker resets include potential false triggers from camera flashes, overlays, or fast pans; NOT ground-truth shot-cut counts.",
        },
        "stratified_by_prior_result_verdict": {
            "prior_supported_result_N18": _strat_summary(sup_clips),
            "prior_unknown_result_N14": _strat_summary(unk_clips),
        },
        "stage_cd_status": {
            "manual_review_status": "PENDING_HUMAN_REVIEW",
            "automated_target_shooter_claimed": False,
            "diagnostic_roi_rule_locked": False,
            "threshold_30pct_crop_loss_evaluated": False,
            "review_sheet_path": str(out_dir / "cd_manual_review_sheet.json"),
            "visual_contact_sheets_generated": 32,
        },
        "runtime_and_vram": {
            "peak_memory_allocated_mib": peak_alloc_mib,
            "peak_memory_reserved_mib": peak_resv_mib,
            "mean_sec_per_clip": round(mean_clip_sec, 3),
            "mean_ms_per_frame": round(sum(clip_times_sec) * 1000.0 / total_frames, 2),
            "projected_sec_7192_train_clips_single_stream": round(mean_clip_sec * 7192.0, 1),
            "projected_sec_1547_val_clips_single_stream": round(mean_clip_sec * 1547.0, 1),
        },
        "code_sha256": cur_code_hashes,
        "per_clip": per_clip_summaries,
    }
    core.atomic_json(out_dir / "step1_summary.json", summary)
    core.atomic_json(out_dir / "cd_manual_review_sheet.json", {
        "schema": "section_3_2_step1_cd_manual_review_v1",
        "manual_review_status": "PENDING_HUMAN_REVIEW",
        "note": "Blank manual review sheet awaiting human inspection. Do NOT treat pending rows as pass or fail. No diagnostic ROI rule is locked yet, so the 30% crop-loss threshold is NOT evaluated.",
        "rows": cd_review_rows,
    })

    # Write Markdown C/D template and main REPORT.md
    cd_lines = [
        "# Section 3.2 Step 1：Stage C / D 人工審查表（狀態：`PENDING_HUMAN_REVIEW`）",
        "",
        "> **重要聲明**：本表尚未完成人工審查（`manual_review_status = PENDING_HUMAN_REVIEW`），**不得宣稱 C/D 通過**；因尚未鎖定診斷 ROI 生成規則，本輪不執行 30% 裁切損失門檻判定。",
        "",
        "| Clip | 原類 / 有效類 | 既有結果分層 | 審查圖 | C: 人工目標可辨識性 | D: 球 / 籃框 / 結果 (`preserved/lost/unevaluable`) |",
        "| :---: | :---: | :--- | :--- | :---: | :---: |",
    ]
    for row in cd_review_rows:
        cd_lines.append(
            f"| `{row['key']}` | `{row['original_class']}` / `{row['effective_class_labelrev1']}` | `{row['prior_result_stratum']}` "
            f"| `{row['visual_sheet']}` | `pending` | `pending` / `pending` / `pending` |"
        )
    (out_dir / "CD_REVIEW_TEMPLATE.md").write_text("\n".join(cd_lines) + "\n", encoding="utf-8")

    gate_15 = summary["stage_a_detection_all_32_clips"]["exploratory_15pct_gate_fixed_at_conf_ge_025"]
    rep_lines = [
        "# Section 3.2 Step 1：固定 32 支 Train（4,909 真實幀）A/B 可行性稽核報告",
        "",
        f"- **狀態**：`{summary['status']}`（總耗時 `{summary['elapsed_total_sec']} s`）",
        f"- **C / D 審查狀態**：**`PENDING_HUMAN_REVIEW`**（已產出 32 張視覺審查圖與空白審查表，尚未完成人工審查，不得宣稱 C/D 通過）",
        "- **邊界保證**：`0` validation、`0` test、`0` ACA 訓練或裁切、`0` 自動重試、`0` 權重下載、`256` 保護檔不動。",
        "",
        "## 1. 預扣原子帳本與模型 Forward 計數稽核",
        f"- 權重：`yolov8n.pt`（官方 `v8.4.0` SHA-256 `{w_info['sha256']}`）",
        f"- 原子帳本：`reserved = {ledger.data['reserved_real_frames']}` / `completed = {ledger.data['completed_real_frames']}` / `failed_or_uncertain = {ledger.data['failed_or_uncertain_real_frames']}` / 唯一 `(clip, frame)` 對 = `{len(seen_clip_frame_pairs)}`",
        f"- 實際模型 `forward()` 計數：`synthetic_warmup = {forward_counts['synthetic_warmup']}`（單次合成零張量）＋ `real_video = {forward_counts['real_video']}` ＝ 總計 **`{forward_counts['synthetic_warmup'] + forward_counts['real_video']}`**（無隱藏 `AutoBackend.warmup()`）",
        "",
        "## 2. Stage A：偵測結果（全部 32 支 / 4,909 原生幀；無 bbox 真值，不宣稱 mAP）",
        f"- **人物候選（`cls=0`）**：有偵測影格 `{total_frames_with_person} / {total_frames}`（**`{summary['stage_a_detection_all_32_clips']['person_frame_coverage_pct']}%`**），零偵測影格 `{total_frames_zero_person}`，平均每幀 `{summary['stage_a_detection_all_32_clips']['mean_person_boxes_per_frame']}` 框。",
        f"- **球（`cls=32`）偵測框出現率（註：非 recall，可能含誤偵）**：",
        f"  - `conf ≥ 0.10`：`{total_frames_ball_010} / {total_frames}`（**`{ball_pct_010}%`**，共 `{total_raw_ball_010}` 框）",
        f"  - `conf ≥ 0.25`（預先鎖定 15% 探索門檻口徑）：`{total_frames_ball_025} / {total_frames}`（**`{ball_pct_025}%`**，共 `{total_raw_ball_025}` 框）→ 達 15% 探索門檻：**`{gate_15['met_exploratory_threshold']}`**",
        "",
        "## 3. Stage B：人物候選專用 ByteTrack ＋ 切鏡重置（球不進 Tracker）",
        f"- 追蹤人物框總計 `{total_tracked_person_boxes}` / 原始人物框 `{total_raw_person_boxes}`（未關聯比例 **`{summary['stage_b_person_tracking_all_32_clips']['unassociated_person_boxes_pct']}%`**）",
        f"- 每片獨立全域人物 ID 數（`clip:seg:tid`）：min `{min(distinct_counts)}` / median **`{float(np.median(distinct_counts))}`** / max `{max(distinct_counts)}`（是否碎片化待人工核對）",
        f"- 切鏡重置觸發次數：共 **`{total_tracker_resets}`** 次（涵蓋 `{sum(1 for c in reset_counts if c >= 1)} / 32` 支影片；min `{min(reset_counts)}` / median `{float(np.median(reset_counts))}` / max `{max(reset_counts)}`；含閃光／平移誤觸發風險，不稱真實切鏡數）",
        "",
        "## 4. 依既有結果判定分層摘要",
        "| 分層 | 影片數 | 總幀數 | 人物候選覆蓋% | 球框出現率 (≥0.10) | 球框出現率 (≥0.25) | 每片中位人物 ID 數 | 重置次數 |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for label, key_s in (("既有結果可判 (`supported_result`)", "prior_supported_result_N18"),
                         ("既有結果未知 (`unknown_result`)", "prior_unknown_result_N14")):
        st = summary["stratified_by_prior_result_verdict"][key_s]
        rep_lines.append(
            f"| {label} | {st['clips']} | {st['frames']} | {st['person_frame_coverage_pct']}% "
            f"| {st['ball_box_presence_pct_conf_ge_010']}% | {st['ball_box_presence_pct_conf_ge_025']}% "
            f"| {st['median_distinct_person_global_track_ids']} | {st['total_tracker_resets']} |"
        )
    rep_lines += [
        "",
        "## 5. 顯存與推論耗時（RTX 5070 Ti, FP32, `batch=1`）",
        f"- 峰值顯存：`allocated = {peak_alloc_mib} MiB` / `reserved = {peak_resv_mib} MiB`",
        f"- 平均耗時：`{summary['runtime_and_vram']['mean_ms_per_frame']} ms / frame`（`{summary['runtime_and_vram']['mean_sec_per_clip']} s / clip`；單流推估 7,192 train 約 `{summary['runtime_and_vram']['projected_sec_7192_train_clips_single_stream']} s`、1,547 val 約 `{summary['runtime_and_vram']['projected_sec_1547_val_clips_single_stream']} s`）",
        "",
        "## 6. 結論與後續停等",
        f"- 若 `conf ≥ 0.25` 球框出現率低於 `15%`，依 v2 契約限定結論為「**本候選暫不接入 ACA**」（不宣稱 YOLOv8 或整個 Section 3.2 不可行）；即使達 15% 亦不自動代表可接入 ACA。",
        "- 本輪已停止，等待審閱 A/B 實測結果與人工 C/D 審查表（`CD_REVIEW_TEMPLATE.md`、`visuals/`）。",
    ]
    (out_dir / "REPORT.md").write_text("\n".join(rep_lines) + "\n", encoding="utf-8")

    print(json.dumps({
        "status": summary["status"],
        "forwards": forward_counts,
        "person_cov_pct": summary["stage_a_detection_all_32_clips"]["person_frame_coverage_pct"],
        "ball_pct_010": ball_pct_010,
        "ball_pct_025": ball_pct_025,
        "met_15pct_at_025": gate_15["met_exploratory_threshold"],
        "median_person_ids": float(np.median(distinct_counts)),
        "total_resets": total_tracker_resets,
        "peak_alloc_mib": peak_alloc_mib,
        "report_path": str(out_dir / "step1_summary.json"),
    }, indent=2))


if __name__ == "__main__":
    run_step1()
