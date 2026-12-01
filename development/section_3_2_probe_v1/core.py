"""Core deterministic preprocessing, class-isolated ByteTrack, shot-cut reset, and pre-reserve ledger.

Strictly isolated from existing ACA/Swin packages and installed Ultralytics code.
Enforces:
  - Fixed 32 train clips only (0 validation, 0 test, 0 other train IDs)
  - Verified local official v8.4.0 yolov8n.pt (SHA-256 checked before load; never downloads)
  - Exact single-pass preprocessing: LetterBox(640x640, auto=False, pad=114, INTER_LINEAR),
    single BGR->RGB, single /255.0, single scale_boxes back to native 320x240
  - Class-isolated BYTETracker: cls=0 (person candidates) ONLY; cls=32 (sports ball) stays raw
  - Every frame including 0-person frames calls BYTETracker.update()
  - Pre-inference atomic frame reservation ledger (hard cap = 4,909 real frames, 0 refunds, 0 auto-retries)
"""
import hashlib
import json
import math
import os
import tempfile
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from zoneinfo import ZoneInfo

import cv2
import numpy as np
import torch
import ultralytics
import yaml
from ultralytics.data.augment import LetterBox
from ultralytics.engine.results import Boxes
from ultralytics.trackers.byte_tracker import BYTETracker
from ultralytics.utils import nms, ops

from development.aca_net_v1 import data as baseline
from development.data_pipeline.pipeline import gate1a

ROOT = Path(__file__).resolve().parents[2]
SOURCE_ROOT = Path("/home/tsai/projects/basketball")
CURRENT = SOURCE_ROOT / "outputs/01_current"
DIAG32 = CURRENT / "input_diagnostic32_20261119_v1"

WEIGHT_PATH = Path("/home/tsai/Downloads/Yolov11/.yolo_test_runtime/weights/yolov8n.pt")
WEIGHT_BYTES = 6549796
WEIGHT_SHA256 = "f59b3d833e2ff32e194b5bb8e08d211dc7c5bdf144b90d2c8412c47ccfc83b36"
BYTETRACK_YAML = Path(ultralytics.__file__).parent / "cfg/trackers/bytetrack.yaml"
BYTETRACK_YAML_SHA256 = "ecb4b539b3f9bbb05415c99e63a2f69b76d1b8f524b67a49b2914a77f1255567"

NATIVE_HW = (240, 320)
IMGSZ = (640, 640)
CONF_FLOOR = 0.10
CONF_HIGH = 0.25
NMS_IOU = 0.70
MAX_DET = 100
TARGET_CLASSES = (0, 32)  # 0=person candidates, 32=sports ball

CUT_HSV_CHANNELS = [0, 1]
CUT_HSV_BINS = [30, 32]
CUT_HSV_RANGES = [0, 180, 0, 256]
CUT_HSV_CORREL_THRESH = 0.65
CUT_L1_DIFF_THRESH = 0.35

PLANNED_CLIPS = 32
PLANNED_REAL_FRAMES = 4909
HARD_CAP_REAL_FRAMES = 4909
MAX_SYNTHETIC_WARMUP_FORWARDS = 1

_LETTERBOX = LetterBox(
    new_shape=IMGSZ,
    auto=False,
    scale_fill=False,
    scaleup=True,
    center=True,
    stride=32,
    padding_value=114,
    interpolation=cv2.INTER_LINEAR,
)


def need(condition, message):
    if not condition:
        raise ValueError(message)


def now_taiwan():
    return datetime.now(ZoneInfo("Asia/Taipei")).isoformat()


def sha_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def package_code_hashes():
    return {
        str(p.relative_to(ROOT)): sha_file(p)
        for p in sorted((ROOT / "development/section_3_2_probe_v1").glob("*.py"))
    }


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix="." + path.name + ".", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
        dir_fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(dir_fd)
        finally:
            os.close(dir_fd)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def verify_weight_file(path=WEIGHT_PATH, *, expected_sha=WEIGHT_SHA256, expected_bytes=WEIGHT_BYTES):
    path = Path(path)
    need(path.is_file() and not path.is_symlink(), f"Weight file missing or symlink: {path}")
    actual_bytes = path.stat().st_size
    need(actual_bytes == expected_bytes, f"Weight byte size mismatch: {actual_bytes} != {expected_bytes}")
    actual_sha = sha_file(path)
    need(actual_sha == expected_sha, f"Weight SHA-256 mismatch: {actual_sha} != {expected_sha}")
    return {"path": str(path), "bytes": actual_bytes, "sha256": actual_sha}


def load_fixed32_manifest():
    """Load exact 32 fixed train clips from input_diagnostic32_20261119_v1."""
    rep = json.loads((DIAG32 / "report.json").read_text(encoding="utf-8"))
    clips = []
    total_frames = 0
    for row in rep["rows"]:
        idx = int(row["review_index"])
        key = f"{idx:02d}"
        ev = json.loads((DIAG32 / key / "evidence.json").read_text(encoding="utf-8"))
        total_frames += int(ev["frame_count"])
        clips.append({
            "key": key,
            "review_index": idx,
            "video_id": ev["video_id"],
            "original_class": row["original_class"],
            "effective_class_labelrev1": "2p1" if idx == 15 else row["original_class"],
            "source_group": ev["source_group"],
            "frame_count": int(ev["frame_count"]),
            "fps": float(ev["fps"]),
            "source_sha256": ev["source_sha256"],
            "prior_label_assessment": row["label_assessment"],
            "prior_outcome_status": row["outcome_status"],
            "prior_flags": list(row["flags"]),
        })
    need(len(clips) == PLANNED_CLIPS and total_frames == PLANNED_REAL_FRAMES,
         f"Fixed 32-clip manifest mismatch: clips={len(clips)}, frames={total_frames}")
    return clips


class Fixed32TrainScope:
    """Strictly authorizes ONLY the 32 fixed train video IDs; rejects validation/test/other train."""
    def __init__(self, source_root=SOURCE_ROOT):
        self.clips = load_fixed32_manifest()
        self.allowed_ids = [c["video_id"] for c in self.clips]
        self.clip_by_id = {c["video_id"]: c for c in self.clips}
        self._video_scope = baseline.VideoScope(
            source_root=source_root, split="train", video_ids=self.allowed_ids
        )

    def authorize(self, video_id):
        need(video_id in self.clip_by_id,
             f"Forbidden video_id outside fixed 32 train set: {video_id}")
        return self._video_scope.authorize(video_id)


def preprocess_native_bgr(bgr):
    """Exact single-pass preprocessing: LetterBox(640x640) -> 1x BGR->RGB -> 1x /255.0 -> [1,3,640,640] fp32."""
    need(isinstance(bgr, np.ndarray) and bgr.dtype == np.uint8 and bgr.shape == (*NATIVE_HW, 3),
         f"Expected native uint8 BGR {(*NATIVE_HW, 3)}, got {getattr(bgr, 'shape', None)} {getattr(bgr, 'dtype', None)}")
    lb_bgr = _LETTERBOX(image=bgr)
    need(lb_bgr.shape == (*IMGSZ, 3) and lb_bgr.dtype == np.uint8,
         f"Unexpected letterboxed shape/dtype: {lb_bgr.shape} {lb_bgr.dtype}")
    rgb_chw = np.ascontiguousarray(lb_bgr[:, :, ::-1].transpose(2, 0, 1))
    tensor = torch.from_numpy(rgb_chw).float().div_(255.0).unsqueeze(0)
    need(tuple(tensor.shape) == (1, 3, *IMGSZ) and tensor.dtype == torch.float32
         and torch.isfinite(tensor).all().item(), "Invalid preprocessed detector tensor")
    return tensor


def postprocess_raw_preds(raw_preds, *, orig_hw=NATIVE_HW):
    """Single NMS pass + single ops.scale_boxes restoration to native 320x240; splits cls=0 and cls=32."""
    det = nms.non_max_suppression(
        raw_preds,
        conf_thres=CONF_FLOOR,
        iou_thres=NMS_IOU,
        classes=list(TARGET_CLASSES),
        agnostic=False,
        max_det=MAX_DET,
    )[0]
    det = det.detach().cpu().float()
    if det.numel() == 0:
        empty = torch.zeros((0, 6), dtype=torch.float32)
        return empty, empty
    need(det.ndim == 2 and det.shape[1] == 6 and torch.isfinite(det).all().item(),
         "Non-finite or malformed post-NMS detections")
    det[:, :4] = ops.scale_boxes(IMGSZ, det[:, :4], orig_hw)
    det[:, [0, 2]] = det[:, [0, 2]].clamp_(0.0, float(orig_hw[1]))
    det[:, [1, 3]] = det[:, [1, 3]].clamp_(0.0, float(orig_hw[0]))
    cls_col = det[:, 5].round().long()
    need(all(int(c) in TARGET_CLASSES for c in cls_col.tolist()), "Unexpected class ID after class-filtered NMS")
    person_det = det[cls_col == 0].contiguous()
    ball_det = det[cls_col == 32].contiguous()
    return person_det, ball_det


def _hsv_hist_l1(bgr):
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], CUT_HSV_CHANNELS, None, CUT_HSV_BINS, CUT_HSV_RANGES)
    cv2.normalize(hist, hist, alpha=1.0, norm_type=cv2.NORM_L1)
    return hist


def detect_shot_cut(prev_bgr, curr_bgr):
    """Deterministic native-320x240 shot-cut/reset detector (evaluated BEFORE tracker update on frame t)."""
    need(prev_bgr.shape == (*NATIVE_HW, 3) and curr_bgr.shape == (*NATIVE_HW, 3),
         "Expected native 320x240 BGR frames for shot-cut check")
    r = float(cv2.compareHist(_hsv_hist_l1(prev_bgr), _hsv_hist_l1(curr_bgr), cv2.HISTCMP_CORREL))
    d = float(np.mean(np.abs(curr_bgr.astype(np.float32) - prev_bgr.astype(np.float32))) / 255.0)
    need(math.isfinite(r) and math.isfinite(d), "Non-finite shot-cut metrics")
    triggers = []
    if r < CUT_HSV_CORREL_THRESH:
        triggers.append("hsv_correl_below_0.65")
    if d > CUT_L1_DIFF_THRESH:
        triggers.append("norm_l1_above_0.35")
    return bool(triggers), r, d, triggers


def make_person_tracker():
    """Instantiate a fresh BYTETracker pinned to installed bytetrack.yaml."""
    need(sha_file(BYTETRACK_YAML) == BYTETRACK_YAML_SHA256, "Installed bytetrack.yaml SHA mismatch")
    cfg = yaml.safe_load(BYTETRACK_YAML.read_text(encoding="utf-8"))
    return BYTETracker(SimpleNamespace(**cfg))


def update_person_tracker(tracker, person_det_nx6, bgr, *, clip_key, segment_idx):
    """Feed ONLY cls=0 person candidates into BYTETracker (including 0-detection frames!)."""
    need(isinstance(person_det_nx6, torch.Tensor) and person_det_nx6.ndim == 2 and person_det_nx6.shape[1] == 6,
         "Expected (N, 6) person detection tensor")
    if person_det_nx6.shape[0] > 0:
        need((person_det_nx6[:, 5].round().long() == 0).all().item(),
             "Class isolation violation: non-person class passed to BYTETracker")
    boxes = Boxes(person_det_nx6.detach().cpu().float(), NATIVE_HW)
    raw_tracks = tracker.update(boxes, img=bgr)
    tracks = []
    if raw_tracks is not None and len(raw_tracks) > 0:
        for row in raw_tracks:
            x1, y1, x2, y2, tid, conf, cls_id, det_idx = row.tolist()
            need(int(round(cls_id)) == 0, "Class isolation violation in BYTETracker output")
            need(all(math.isfinite(v) for v in (x1, y1, x2, y2, conf)), "Non-finite track coordinate")
            tid_int = int(round(tid))
            tracks.append({
                "global_track_id": f"{clip_key}:seg{segment_idx:03d}:tid{tid_int}",
                "segment_idx": segment_idx,
                "local_track_id": tid_int,
                "xyxy": [round(x1, 3), round(y1, 3), round(x2, 3), round(y2, 3)],
                "conf": round(conf, 6),
                "cls": 0,
                "det_idx": int(round(det_idx)),
            })
    return tracks


class PreReserveFrameLedger:
    """Pre-inference atomic frame ledger: reserves BEFORE forward, never refunds on failure, rejects duplicates."""
    def __init__(self, path: Path, *, planned_frames=PLANNED_REAL_FRAMES, hard_cap=HARD_CAP_REAL_FRAMES):
        self.path = Path(path)
        self.hard_cap = int(hard_cap)
        self._seen_frame_keys = set()
        if self.path.exists():
            self.data = json.loads(self.path.read_text(encoding="utf-8"))
            for cid, entry in self.data.get("clips", {}).items():
                for fi in range(int(entry.get("reserved_frames", 0))):
                    self._seen_frame_keys.add((cid, fi))
        else:
            self.data = {
                "schema": "section_3_2_step1_prereserve_frame_ledger_v1",
                "planned_real_frames": int(planned_frames),
                "hard_cap_real_frames": int(hard_cap),
                "reserved_real_frames": 0,
                "completed_real_frames": 0,
                "failed_or_uncertain_real_frames": 0,
                "synthetic_warmup_forwards": 0,
                "automatic_retries_allowed": 0,
                "clips": {},
            }
            self._flush()
        need(self.data["reserved_real_frames"] <= self.hard_cap,
             "Pre-existing ledger already exceeded real-frame hard cap")

    def _flush(self):
        atomic_json(self.path, self.data)

    def record_synthetic_warmup(self):
        need(self.data["synthetic_warmup_forwards"] < MAX_SYNTHETIC_WARMUP_FORWARDS,
             "Exceeded synthetic warmup forward cap (1)")
        self.data["synthetic_warmup_forwards"] += 1
        self._flush()

    def reserve_clip(self, clip_key, video_id, frame_count):
        frame_count = int(frame_count)
        need(frame_count > 0, "Frame count must be positive")
        need(clip_key not in self.data["clips"], f"Duplicate clip reservation rejected: {clip_key}")
        for fi in range(frame_count):
            need((clip_key, fi) not in self._seen_frame_keys,
                 f"Duplicate (clip_id, frame_index) rejected: ({clip_key}, {fi})")
        need(self.data["reserved_real_frames"] + frame_count <= self.hard_cap,
             f"Real-frame hard cap ({self.hard_cap}) would be exceeded by reserving {clip_key} ({frame_count} frames)")
        for fi in range(frame_count):
            self._seen_frame_keys.add((clip_key, fi))
        self.data["reserved_real_frames"] += frame_count
        self.data["clips"][clip_key] = {
            "video_id": video_id,
            "status": "reserved",
            "reserved_frames": frame_count,
            "completed_frames": 0,
            "failed_or_uncertain_frames": 0,
            "reserved_at_taiwan": now_taiwan(),
        }
        self._flush()

    def complete_clip(self, clip_key, completed_frames):
        entry = self.data["clips"][clip_key]
        need(entry["status"] == "reserved", f"Clip {clip_key} not in reserved state")
        need(int(completed_frames) == entry["reserved_frames"],
             f"Completed frames {completed_frames} != reserved {entry['reserved_frames']} on {clip_key}")
        entry["status"] = "completed"
        entry["completed_frames"] = int(completed_frames)
        entry["failed_or_uncertain_frames"] = 0
        entry["completed_at_taiwan"] = now_taiwan()
        self.data["completed_real_frames"] += int(completed_frames)
        self._flush()

    def fail_clip(self, clip_key, completed_frames_before_error, error_message):
        entry = self.data["clips"][clip_key]
        completed_frames_before_error = int(completed_frames_before_error)
        uncertain = entry["reserved_frames"] - completed_frames_before_error
        need(uncertain >= 0, "Invalid failed frame count")
        entry["status"] = "failed_or_uncertain"
        entry["completed_frames"] = completed_frames_before_error
        entry["failed_or_uncertain_frames"] = uncertain
        entry["error"] = str(error_message)
        entry["failed_at_taiwan"] = now_taiwan()
        # NEVER refund reserved_real_frames!
        self.data["completed_real_frames"] += completed_frames_before_error
        self.data["failed_or_uncertain_real_frames"] += uncertain
        self._flush()


def decode_full_native_clip(scope: Fixed32TrainScope, clip_meta):
    """Sequentially decode all native 320x240 uint8 BGR frames of an authorized fixed-32 train clip."""
    vid = clip_meta["video_id"]
    source_sha = baseline.guarded_source_sha256(scope._video_scope, vid)
    need(source_sha == clip_meta["source_sha256"], f"Source SHA changed on {vid}")
    _, path = scope.authorize(vid)
    fd = gate1a.open_guarded(path)
    cap = None
    try:
        before = os.fstat(fd)
        cap = cv2.VideoCapture(f"/proc/self/fd/{fd}", cv2.CAP_FFMPEG)
        need(cap.isOpened(), f"Cannot open authorized video: {vid}")
        raw_count = float(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        need(math.isfinite(raw_count) and int(round(raw_count)) == clip_meta["frame_count"],
             f"Frame count mismatch on {vid}: {raw_count} vs {clip_meta['frame_count']}")
        frames = []
        for idx in range(clip_meta["frame_count"]):
            ok, bgr = cap.read()
            need(ok, f"Truncated frame {idx} on {vid}")
            need(isinstance(bgr, np.ndarray) and bgr.dtype == np.uint8 and bgr.shape == (*NATIVE_HW, 3),
                 f"Bad native frame on {vid} frame {idx}")
            frames.append(bgr)
        need(not cap.read()[0], f"Extra frames beyond metadata count on {vid}")
        need(baseline._identity(os.fstat(fd)) == baseline._identity(before),
             f"Source video mutated during decode: {vid}")
        return frames, source_sha
    finally:
        if cap is not None:
            cap.release()
        os.close(fd)
