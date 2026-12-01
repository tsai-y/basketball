"""0-Model, 0-GPU, 0-Real-Video Synthetic Wiring & Ledger Acceptance for Section 3.2 Step 1.

Must pass BEFORE running the bounded 32-clip (4,909-frame) GPU audit.
"""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import hashlib
import json
import shutil
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from . import core

ROOT = core.ROOT
OUT_DIR = core.CURRENT / "section_3_2_step1_synthetic_check_20261201_v1"
need = core.need


def _expect_reject(fn, label):
    try:
        fn()
    except ValueError:
        return True
    raise AssertionError(f"Expected ValueError for {label}")


def run_synthetic_check(out_dir: Path = OUT_DIR):
    cv2.setNumThreads(1)
    torch.set_num_threads(4)
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = out_dir / "_tmp_synthetic"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    need(not torch.cuda.is_available(), "CUDA must be disabled in 0-model synthetic check")

    # 1. Exact LetterBox(640x640) + 1x BGR->RGB + 1x /255.0 + 1x scale_boxes round-trip
    synth_bgr = np.zeros((240, 320, 3), dtype=np.uint8)
    synth_bgr[:, :, 0] = 20   # B
    synth_bgr[:, :, 1] = 100  # G
    synth_bgr[:, :, 2] = 220  # R
    x = core.preprocess_native_bgr(synth_bgr)
    need(tuple(x.shape) == (1, 3, 640, 640) and x.dtype == torch.float32, "Wrong preprocessed shape")
    # Top/bottom 80px must be pad 114/255; center pixel (y=320, x=320) must be RGB=(220,100,20)/255!
    pad_val = 114.0 / 255.0
    need(abs(float(x[0, 0, 10, 10]) - pad_val) < 1e-6 and abs(float(x[0, 0, 630, 10]) - pad_val) < 1e-6,
         "LetterBox top/bottom pad mismatch")
    need(
        abs(float(x[0, 0, 320, 320]) - 220.0 / 255.0) < 1e-6
        and abs(float(x[0, 1, 320, 320]) - 100.0 / 255.0) < 1e-6
        and abs(float(x[0, 2, 320, 320]) - 20.0 / 255.0) < 1e-6,
        "BGR->RGB or /255.0 scaling mismatch",
    )

    # Synthetic raw YOLOv8 prediction tensor: shape (1, 84, 3) -> [cx, cy, w, h, 80 class scores]
    # Native box 1 (person, cls=0): [50, 40, 110, 160] -> letterbox (scale=2, pad_y=80): [100, 160, 220, 400] -> cx=160, cy=280, w=120, h=240
    # Native box 2 (ball, cls=32):  [150, 100, 162, 112] -> letterbox: [300, 280, 324, 304] -> cx=312, cy=292, w=24, h=24
    # Native box 3 (low-score person, conf=0.15): [200, 50, 250, 170] -> letterbox: [400, 180, 500, 420] -> cx=450, cy=300, w=100, h=240
    raw = torch.zeros((1, 84, 3), dtype=torch.float32)
    raw[0, :4, 0] = torch.tensor([160.0, 280.0, 120.0, 240.0])
    raw[0, 4 + 0, 0] = 0.85
    raw[0, :4, 1] = torch.tensor([312.0, 292.0, 24.0, 24.0])
    raw[0, 4 + 32, 1] = 0.60
    raw[0, :4, 2] = torch.tensor([450.0, 300.0, 100.0, 240.0])
    raw[0, 4 + 0, 2] = 0.15

    p_det, b_det = core.postprocess_raw_preds(raw)
    need(p_det.shape == (2, 6) and b_det.shape == (1, 6), f"Unexpected split shapes: {p_det.shape}, {b_det.shape}")
    need(torch.allclose(p_det[0, :4], torch.tensor([50.0, 40.0, 110.0, 160.0]), atol=1e-4), "Person scale_boxes mismatch")
    need(torch.allclose(b_det[0, :4], torch.tensor([150.0, 100.0, 162.0, 112.0]), atol=1e-4), "Ball scale_boxes mismatch")

    # 2. Class isolation + 0-person frame update + shot-cut reset timing
    tracker = core.make_person_tracker()
    # Passing ball into update_person_tracker MUST raise!
    rej_ball_in_tracker = _expect_reject(
        lambda: core.update_person_tracker(tracker, b_det, synth_bgr, clip_key="01", segment_idx=0),
        "ball class in BYTETracker",
    )
    # Frame 0: valid person_det -> track created
    tr0 = core.update_person_tracker(tracker, p_det, synth_bgr, clip_key="01", segment_idx=0)
    need(tracker.frame_id == 1 and len(tr0) >= 1 and tr0[0]["global_track_id"] == "01:seg000:tid1",
         f"Frame 0 tracking unexpected: {tr0}")
    # Frame 1: 0-person frame -> tracker MUST still advance frame_id and age lost tracks
    empty_p = torch.zeros((0, 6), dtype=torch.float32)
    tr1 = core.update_person_tracker(tracker, empty_p, synth_bgr, clip_key="01", segment_idx=0)
    need(tracker.frame_id == 2 and len(tr1) == 0 and len(tracker.lost_stracks) >= 1,
         "Zero-person frame did not update tracker / age lost_stracks")

    # Shot-cut detection & reset timing (identical frame -> no cut; inverted frame -> cut triggered BEFORE update)
    cut_same, r_same, d_same, _ = core.detect_shot_cut(synth_bgr, synth_bgr)
    need(not cut_same and abs(r_same - 1.0) < 1e-5 and d_same == 0.0, "Identical frames falsely triggered cut")
    cut_frame = np.full((240, 320, 3), 240, dtype=np.uint8)
    cut_frame[:, :, 2] = 10
    cut_trig, r_diff, d_diff, trig_reasons = core.detect_shot_cut(synth_bgr, cut_frame)
    need(cut_trig and len(trig_reasons) >= 1, "Synthetic hard cut failed to trigger")
    seg_idx = 1
    tracker = core.make_person_tracker()
    tr_post = core.update_person_tracker(tracker, p_det, cut_frame, clip_key="01", segment_idx=seg_idx)
    need(tracker.frame_id == 1 and tr_post[0]["global_track_id"] == "01:seg001:tid1",
         f"Post-cut reset ID format mismatch: {tr_post}")

    # 3. Pre-inference atomic frame ledger checks (pre-reserve, duplicate reject, hard cap, no refund on fail)
    led_path = tmp_dir / "test_ledger.json"
    led = core.PreReserveFrameLedger(led_path, planned_frames=10, hard_cap=10)
    led.record_synthetic_warmup()
    rej_extra_warmup = _expect_reject(led.record_synthetic_warmup, "2nd synthetic warmup")
    led.reserve_clip("01", "v1", 6)
    need(led.data["reserved_real_frames"] == 6 and led.data["completed_real_frames"] == 0, "Pre-reserve count wrong")
    rej_dup_clip = _expect_reject(lambda: led.reserve_clip("01", "v1", 2), "duplicate clip")
    rej_cap = _expect_reject(lambda: led.reserve_clip("02", "v2", 5), "hard cap overflow")
    led.complete_clip("01", 6)
    led.reserve_clip("02", "v2", 4)
    led.fail_clip("02", 1, "simulated interruption")
    # Reload from disk and verify NO refund on failure (reserved stays 10, completed=7, failed_or_uncertain=3)
    led_reloaded = core.PreReserveFrameLedger(led_path, planned_frames=10, hard_cap=10)
    need(
        led_reloaded.data["reserved_real_frames"] == 10
        and led_reloaded.data["completed_real_frames"] == 7
        and led_reloaded.data["failed_or_uncertain_real_frames"] == 3,
        f"Non-refund failure accounting wrong: {led_reloaded.data}",
    )
    rej_retry_after_fail = _expect_reject(lambda: led_reloaded.reserve_clip("02", "v2", 4), "retry duplicate clip")

    # 4. Fixed-32 scope guard + weight SHA-256 verification (0 weight load, 0 video opens)
    scope = core.Fixed32TrainScope()
    rej_val_id = _expect_reject(lambda: scope.authorize("2p0/2p0_v101_000001_x264.mp4"), "out-of-scope video")
    w_info = core.verify_weight_file()
    rej_bad_sha = _expect_reject(lambda: core.verify_weight_file(expected_sha="0" * 64), "wrong weight SHA")

    shutil.rmtree(tmp_dir)
    need(not tmp_dir.exists(), "Temp cleanup failed")

    report = {
        "status": "PASS_SYNTHETIC_NO_MODEL",
        "elapsed_sec": round(time.monotonic() - t0, 3),
        "resource_scope": {
            "gpu_used": False,
            "model_weights_loaded": False,
            "real_videos_opened": 0,
            "validation_or_test_accessed": 0,
        },
        "verified_weight_metadata": w_info,
        "checks": {
            "letterbox_bgr2rgb_div255_scale_boxes_exact": True,
            "class_isolation_ball_rejected_by_tracker": rej_ball_in_tracker,
            "zero_person_frame_updates_tracker_and_ages_lost": True,
            "shot_cut_resets_before_update_with_global_id": True,
            "prereserve_ledger_extra_warmup_rejected": rej_extra_warmup,
            "prereserve_ledger_duplicate_rejected": rej_dup_clip,
            "prereserve_ledger_hard_cap_rejected": rej_cap,
            "prereserve_ledger_no_refund_on_failure": True,
            "prereserve_ledger_no_auto_retry_duplicate": rej_retry_after_fail,
            "fixed32_scope_rejects_out_of_list": rej_val_id,
            "weight_sha_guard_rejects_mismatch": rej_bad_sha,
        },
        "code_sha256": core.package_code_hashes(),
    }
    rep_path = out_dir / "synthetic_report.json"
    core.atomic_json(rep_path, report)
    print(json.dumps({
        "status": report["status"],
        "elapsed_sec": report["elapsed_sec"],
        "report_path": str(rep_path),
    }, indent=2))


if __name__ == "__main__":
    run_synthetic_check()
