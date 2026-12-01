"""Isolated on-the-fly native-320x240 CLAHE-only data adapter and shared identity guards.

Strictly enforces train/validation scope via FoundationScope (test rejected before
any path access). Applies identical deterministic CLAHE-only preprocessing (no Median)
to both train and validation BEFORE INTER_AREA resize.
"""
import copy
import hashlib
import math
import os

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from development.aca_net_v1 import data as baseline
from development.adjudicated_input_v1 import adapter as labels
from development.data_pipeline.pipeline import gate1a
from . import preproc

FRAMES = baseline.FRAMES
HEIGHT = baseline.HEIGHT
WIDTH = baseline.WIDTH
need = labels.need


def tensor_sha(tensor):
    return hashlib.sha256(tensor.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def require_clahe_only_identity(obj, *, expected_mode=preproc.CANONICAL_MODE):
    """Enforce explicit CLAHE-only preprocessing identity on plans, batches, and checkpoints."""
    preproc.validate_mode(expected_mode)
    need(
        obj.get("preprocessing_version") == preproc.VERSION
        and obj.get("preprocessing_policy_sha256") == preproc.POLICY_SHA
        and obj.get("preprocessing_mode") == expected_mode,
        f"CLAHE-only preprocessing identity mismatch (expected mode={expected_mode!r})",
    )
    if expected_mode != "bypass":
        need(
            obj.get("input_contract_sha256") is None
            and obj.get("fixed_uniform_tensor_match_claimed") is False,
            "Non-bypass preprocessing must not claim raw-pixel input_contract_sha256",
        )


def verify_checkpoint_identity(raw_payload, plan, *, expected_mode=preproc.CANONICAL_MODE):
    """Shared top-level checkpoint identity check used by BOTH formal and readiness resume()."""
    need(isinstance(raw_payload, dict), "Checkpoint payload must be a mapping")
    need(
        raw_payload.get("data_version") == plan["data_version"]
        and raw_payload.get("label_revision_sha256") == plan["label_revision_sha256"]
        and raw_payload.get("preprocessing_version") == plan["preprocessing_version"]
        and raw_payload.get("preprocessing_policy_sha256") == plan["preprocessing_policy_sha256"]
        and raw_payload.get("preprocessing_mode") == expected_mode,
        "Checkpoint top-level preprocessing/revision identity mismatch",
    )


def decode_uniform50_clahe_only(scope, video_id, *, mode=preproc.CANONICAL_MODE, return_native_rgb=False):
    """Sequentially decode authorized video, apply CLAHE-only (no Median) on selected 50 native frames, then resize."""
    preproc.validate_mode(mode)
    row, path = scope.authorize(video_id)
    fd = gate1a.open_guarded(path)
    cap = None
    clahe = preproc._make_clahe() if mode == "clahe_only" else None
    try:
        before = os.fstat(fd)
        cap = cv2.VideoCapture(f"/proc/self/fd/{fd}", cv2.CAP_FFMPEG)
        need(cap.isOpened(), "Cannot decode authorized source")
        raw_count = float(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        need(
            math.isfinite(raw_count) and raw_count >= FRAMES
            and abs(raw_count - round(raw_count)) < 1e-6,
            "Invalid/short source frame count",
        )
        need(math.isfinite(fps) and fps > 0, "Invalid source FPS")
        n = int(round(raw_count))
        indices = baseline.uniform_indices(n)
        wanted = set(indices)
        retained_resized = []
        retained_native = [] if return_native_rgb else None
        for index in range(n):
            ok, bgr = cap.read()
            need(ok, f"Truncated source at frame {index}")
            need(
                isinstance(bgr, np.ndarray) and bgr.dtype == np.uint8 and bgr.shape == (240, 320, 3),
                "Expected original 320x240 BGR frame",
            )
            if index in wanted:
                proc_bgr = preproc.apply_bgr_frame(bgr, mode=mode, clahe=clahe)
                rgb_native = cv2.cvtColor(proc_bgr, cv2.COLOR_BGR2RGB)
                if return_native_rgb:
                    retained_native.append(rgb_native)
                retained_resized.append(
                    cv2.resize(rgb_native, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA)
                )
        need(not cap.read()[0], "Metadata frame count is smaller than decoded count")
        need(len(retained_resized) == FRAMES, "Incomplete 50-frame selection")
        need(baseline._identity(os.fstat(fd)) == baseline._identity(before), "Source changed while decoding")
        metadata = {
            "frame_count": n,
            "fps": fps,
            "selected_indices": indices,
            "selected_times_seconds": [i / fps for i in indices],
            "decoder": "OpenCV_CAP_FFMPEG_sequential_authorized_fd",
            "video_open_count": 1,
            "decoded_frames": n,
            "eof_check_reads": 1,
            "source_unchanged_during_decode": True,
            "source_size_bytes": before.st_size,
            "times_are_nominal_index_over_fps_not_verified_pts": True,
            "preprocessing": {
                "version": preproc.VERSION,
                "policy_sha256": preproc.POLICY_SHA,
                "mode": mode,
                "median_enabled": False,
                "opencv_version": cv2.__version__,
                "applied_at_native_resolution": [240, 320],
                "stateless_selected50_equivalent_to_full_clip": True,
            },
        }
        resized_clip = np.stack(retained_resized)
        if return_native_rgb:
            return resized_clip, np.stack(retained_native), metadata, row
        return resized_clip, metadata, row
    finally:
        if cap is not None:
            cap.release()
        os.close(fd)


class ClaheOnlyDataset(Dataset):
    """Adjudicated labelrev1 dataset with deterministic native-320x240 CLAHE-only preprocessing."""
    def __init__(self, *, source_root, split, mode=preproc.CANONICAL_MODE, video_ids=None):
        preproc.validate_mode(mode)
        need(split in ("train", "validation"), "Only train/validation accepted")
        self.mode = mode
        self.split = split
        self.revision = labels.LabelRevision()
        self.scope = labels.f.FoundationScope(source_root=source_root, split=split, video_ids=video_ids)
        self._ids = tuple(r["video_id"] for r in self.scope.rows)

    def __len__(self):
        return len(self._ids)

    def __getitem__(self, index):
        video_id = self._ids[index]
        ref = self.revision.record(video_id, self.split)
        source_sha = baseline.guarded_source_sha256(self.scope, video_id)
        need(source_sha == ref["source_sha256"], "Source SHA changed")
        rgb, meta, row = decode_uniform50_clahe_only(self.scope, video_id, mode=self.mode)
        need(
            row["original_class"] == ref["original_class"]
            and row["source_group"] == ref["source_group"],
            "Source provenance mismatch",
        )
        tensor = baseline.normalize_rgb(rgb)
        need(
            tuple(tensor.shape) == (3, FRAMES, HEIGHT, WIDTH) and tensor.dtype == torch.float32
            and tensor.device.type == "cpu" and tensor.is_contiguous()
            and torch.isfinite(tensor).all().item(),
            "Invalid preprocessed tensor",
        )
        t_sha = tensor_sha(tensor)
        if self.mode == "bypass":
            need(t_sha == ref["tensor_sha256"], "Bypass tensor deviated from historical baseline reference")
        meta.update(
            data_version=labels.VERSION,
            label_revision_sha256=labels.MANIFEST_SHA,
            label_patch_sha256=labels.PATCH_SHA,
            pixel_contract_parent_sha256=labels.f.CONTRACT_SHA256,
            input_contract_sha256=labels.f.CONTRACT_SHA256 if self.mode == "bypass" else None,
            source_sha256=source_sha,
            tensor_sha256=t_sha,
            fixed_uniform_reference_tensor_sha256=ref["tensor_sha256"],
            fixed_uniform_tensor_match_claimed=(self.mode == "bypass"),
        )
        return dict(
            tensor=tensor,
            video_id=video_id,
            split=self.split,
            source_group=ref["source_group"],
            class_id=ref["class_id"],
            binary_label=ref["binary_label"],
            original_class=ref["original_class"],
            original_class_id=ref["original_class_id"],
            effective_class=ref["effective_class"],
            metadata=meta,
        )


class ClaheOnlyCollator:
    """Historical eight-class batch schema with explicit CLAHE-only preprocessing identity."""
    def __init__(self, mode=preproc.CANONICAL_MODE):
        preproc.validate_mode(mode)
        self.mode = mode
        self.revision = labels.LabelRevision()

    def __call__(self, items):
        need(bool(items) and len({x["split"] for x in items}) == 1, "Empty/mixed splits")
        split = items[0]["split"]
        need(split in ("train", "validation"), "Only train/validation accepted")
        need(len({x["video_id"] for x in items}) == len(items), "Duplicate IDs")
        for item in items:
            ref = self.revision.record(item["video_id"], split)
            m = item["metadata"]
            x = item["tensor"]
            need(
                all(item[k] == ref[k] for k in (
                    "class_id", "binary_label", "original_class", "original_class_id",
                    "effective_class", "source_group", "split",
                )),
                "Label/split provenance mismatch",
            )
            need(
                isinstance(x, torch.Tensor) and x.device.type == "cpu" and x.dtype == torch.float32
                and tuple(x.shape) == (3, FRAMES, HEIGHT, WIDTH) and x.is_contiguous()
                and torch.isfinite(x).all().item(),
                "Invalid tensor in ClaheOnlyCollator",
            )
            need(
                m["data_version"] == labels.VERSION
                and m["label_revision_sha256"] == labels.MANIFEST_SHA
                and m["label_patch_sha256"] == labels.PATCH_SHA
                and m["source_sha256"] == ref["source_sha256"]
                and m["source_size_bytes"] == ref["source_size_bytes"],
                "Source/revision metadata mismatch",
            )
            p_meta = m.get("preprocessing", {})
            need(
                p_meta.get("version") == preproc.VERSION
                and p_meta.get("policy_sha256") == preproc.POLICY_SHA
                and p_meta.get("mode") == self.mode
                and p_meta.get("median_enabled") is False
                and p_meta.get("applied_at_native_resolution") == [240, 320],
                "CLAHE-only preprocessing metadata mismatch",
            )
            need(m["tensor_sha256"] == tensor_sha(x), "Tensor SHA mismatch")
            if self.mode == "bypass":
                need(
                    m["tensor_sha256"] == ref["tensor_sha256"]
                    and m["input_contract_sha256"] == labels.f.CONTRACT_SHA256
                    and m["fixed_uniform_tensor_match_claimed"] is True,
                    "Bypass contract mismatch",
                )
            else:
                need(
                    m["input_contract_sha256"] is None
                    and m["fixed_uniform_tensor_match_claimed"] is False,
                    "Non-bypass must not claim original raw-pixel contract",
                )
        return dict(
            tensor=torch.stack([x["tensor"] for x in items]),
            targets=torch.tensor([x["class_id"] for x in items], dtype=torch.long),
            binary_targets=torch.tensor([x["binary_label"] for x in items], dtype=torch.long),
            records=[
                {
                    k: copy.deepcopy(x[k])
                    for k in (
                        "video_id", "original_class", "original_class_id",
                        "effective_class", "source_group", "split", "metadata",
                    )
                }
                for x in items
            ],
            data_version=labels.VERSION,
            label_revision_sha256=labels.MANIFEST_SHA,
            label_patch_sha256=labels.PATCH_SHA,
            pixel_contract_parent_sha256=labels.f.CONTRACT_SHA256,
            preprocessing_version=preproc.VERSION,
            preprocessing_policy_sha256=preproc.POLICY_SHA,
            preprocessing_mode=self.mode,
            input_contract_sha256=labels.f.CONTRACT_SHA256 if self.mode == "bypass" else None,
            fixed_uniform_tensor_match_claimed=(self.mode == "bypass"),
        )
