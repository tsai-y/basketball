"""On-the-fly native-320x240 Section 3.1 + direct 224x224 INTER_AREA data adapter for Exp 5A.

Pipeline order (explicitly locked):
  - Train: decode native 320x240 BGR -> Temporal50 stratified indices -> native-320x240
    Median(3x3) + LAB L CLAHE(3x3, 0.8) -> BGR2RGB -> direct INTER_AREA resize to 224x224 ->
    clip_flip_color_light_v2_224x224 (exact same SHA256 draws) & ImageNet normalize.
  - Validation: decode native 320x240 BGR -> uniform 50 indices -> identical native-320x240
    Median(3x3) + LAB L CLAHE(3x3, 0.8) -> BGR2RGB -> direct INTER_AREA resize to 224x224 ->
    ImageNet normalize (zero augmentation).
Zero test access; zero 120x160 intermediate resize; zero protected files touched.
"""
from __future__ import annotations

from copy import deepcopy
import math
import os

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from development.aca_binary_v1.runtime import EpochStream as BaseStream
from development.aca_eight_class_data_v1.gpu_readiness import tensor_sha
from development.aca_net_v1 import data as baseline
from development.aca_preproc_v1 import data as preproc_data
from development.aca_preproc_v1 import preproc
from development.aca_temporal_v1 import sampling
from development.adjudicated_input_v1 import adapter as labels
from development.data_pipeline.pipeline import gate1a
from development.swin3d_t_binary50_spatial_224_v1 import augment as aug224

SEED = 20261024
CANONICAL_MODE = "median_clahe"
FRAMES = aug224.FRAMES  # 50
HEIGHT = aug224.HEIGHT  # 224
WIDTH = aug224.WIDTH    # 224
need = labels.need


def _decode_selected_preproc_224(scope, video_id, indices_fn, *, mode=CANONICAL_MODE, order_desc: str):
    preproc.validate_mode(mode)
    row, path = scope.authorize(video_id)
    fd = gate1a.open_guarded(path)
    cap = None
    clahe = preproc._make_clahe() if mode in ("clahe_only", "median_clahe") else None
    try:
        before = os.fstat(fd)
        cap = cv2.VideoCapture(f"/proc/self/fd/{fd}", cv2.CAP_FFMPEG)
        need(cap.isOpened(), "Cannot decode authorized source")
        raw_count = float(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        need(
            math.isfinite(raw_count)
            and raw_count >= FRAMES
            and abs(raw_count - round(raw_count)) < 1e-6,
            "Invalid/short source frame count",
        )
        need(math.isfinite(fps) and fps > 0, "Invalid source FPS")
        n = int(round(raw_count))
        indices = list(indices_fn(n))
        wanted = set(indices)
        retained = []
        for index in range(n):
            ok, bgr = cap.read()
            need(ok, f"Truncated source at frame {index}")
            need(
                isinstance(bgr, np.ndarray)
                and bgr.dtype == np.uint8
                and bgr.shape == (240, 320, 3),
                "Expected original 320x240 BGR frame",
            )
            if index in wanted:
                proc_bgr = preproc.apply_bgr_frame(bgr, mode=mode, clahe=clahe)
                rgb_native = cv2.cvtColor(proc_bgr, cv2.COLOR_BGR2RGB)
                retained.append(cv2.resize(rgb_native, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA))
        need(not cap.read()[0], "Metadata frame count is smaller than decoded count")
        need(len(retained) == FRAMES, "Incomplete 50-frame selection")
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
            "resize_output_hw": [HEIGHT, WIDTH],
            "resize_interpolation": "cv2.INTER_AREA",
            "preprocessing": {
                "version": preproc.VERSION,
                "policy_sha256": preproc.POLICY_SHA,
                "mode": mode,
                "opencv_version": cv2.__version__,
                "applied_at_native_resolution": [240, 320],
                "order_relative_to_spatial_aug": order_desc,
                "stateless_selected50_equivalent_to_full_clip": True,
            },
        }
        return np.stack(retained), metadata, row
    finally:
        if cap is not None:
            cap.release()
        os.close(fd)


def decode_uniform50_preproc_224(scope, video_id, *, mode=CANONICAL_MODE):
    return _decode_selected_preproc_224(
        scope,
        video_id,
        lambda n: baseline.uniform_indices(n),
        mode=mode,
        order_desc="preproc_3_1_native320x240_then_direct_resize224x224_val_no_aug",
    )


def decode_stratified50_preproc_224(scope, video_id, seed, epoch, *, mode=CANONICAL_MODE):
    return _decode_selected_preproc_224(
        scope,
        video_id,
        lambda n: sampling.indices(n, seed, epoch, video_id),
        mode=mode,
        order_desc="preproc_3_1_native320x240_then_direct_resize224x224_then_spatial_aug",
    )


class SwinEightClassPreproc31Res224Dataset(Dataset):
    """Top-level picklable Dataset matching VerifiedDataset(source_root, split, ids, reference)."""

    def __init__(self, source_root, split, ids, reference, *, mode=CANONICAL_MODE):
        preproc.validate_mode(mode)
        need(split in ("train", "validation"), "Only train/validation accepted")
        self.mode = mode
        self.split = split
        self.epoch = None
        self.revision = labels.LabelRevision()
        need(reference == self.revision._manifest["reference"], "Reference differs from labelrev1 revision")
        self.scope = labels.f.FoundationScope(source_root=source_root, split=split, video_ids=ids)
        self._ids = tuple(r["video_id"] for r in self.scope.rows)

    def set_epoch(self, epoch):
        need(type(epoch) is int and 0 <= epoch < 30, "Invalid epoch")
        self.epoch = epoch

    def __len__(self):
        return len(self._ids)

    def __getitem__(self, index):
        vid = self._ids[index]
        ref = self.revision.record(vid, self.split)
        source_sha = baseline.guarded_source_sha256(self.scope, vid)
        need(source_sha == ref["source_sha256"], "Source SHA changed before decode")

        if self.split == "validation":
            rgb, meta, row = decode_uniform50_preproc_224(self.scope, vid, mode=self.mode)
            need(
                row["original_class"] == ref["original_class"]
                and row["source_group"] == ref["source_group"],
                "Source provenance mismatch",
            )
            tensor = aug224.normalize_rgb_224(rgb)
            need(
                tuple(tensor.shape) == (3, FRAMES, HEIGHT, WIDTH)
                and tensor.dtype == torch.float32
                and tensor.device.type == "cpu"
                and tensor.is_contiguous()
                and torch.isfinite(tensor).all().item(),
                "Invalid 224x224 validation tensor",
            )
            t_sha = tensor_sha(tensor)
            meta.update(
                data_version=labels.VERSION,
                label_revision_sha256=labels.MANIFEST_SHA,
                label_patch_sha256=labels.PATCH_SHA,
                pixel_contract_parent_sha256=labels.f.CONTRACT_SHA256,
                input_contract_sha256=None,
                source_sha256=source_sha,
                tensor_sha256=t_sha,
                fixed_uniform_reference_tensor_sha256=ref["tensor_sha256"],
                fixed_uniform_tensor_match_claimed=False,
            )
            return dict(
                tensor=tensor,
                video_id=vid,
                split="validation",
                source_group=ref["source_group"],
                class_id=ref["class_id"],
                binary_label=ref["binary_label"],
                original_class=ref["original_class"],
                original_class_id=ref["original_class_id"],
                effective_class=ref["effective_class"],
                metadata=meta,
            )

        need(self.epoch is not None, "Explicit train epoch required")
        rgb, meta, row = decode_stratified50_preproc_224(self.scope, vid, SEED, self.epoch, mode=self.mode)
        need(
            row["original_class"] == ref["original_class"]
            and row["source_group"] == ref["source_group"],
            "Source provenance mismatch",
        )
        tensor, spatial = aug224.transform_224(rgb, "train", SEED, self.epoch, vid)
        need(
            tuple(tensor.shape) == (3, FRAMES, HEIGHT, WIDTH)
            and tensor.dtype == torch.float32
            and tensor.device.type == "cpu"
            and tensor.is_contiguous()
            and torch.isfinite(tensor).all().item(),
            "Invalid 224x224 train tensor",
        )
        t_sha = tensor_sha(tensor)
        meta.update(
            data_version=labels.VERSION,
            label_revision_sha256=labels.MANIFEST_SHA,
            label_patch_sha256=labels.PATCH_SHA,
            source_sha256=source_sha,
            tensor_sha256=t_sha,
            temporal_sampling_version=sampling.VERSION,
            temporal_seed=SEED,
            epoch_index=self.epoch,
            pixel_contract_parent_sha256=labels.f.CONTRACT_SHA256,
            fixed_uniform_reference_tensor_sha256=ref["tensor_sha256"],
            input_contract_sha256=None,
            fixed_uniform_tensor_match_claimed=False,
            spatial_augmentation=spatial,
        )
        return dict(
            tensor=tensor,
            video_id=vid,
            split="train",
            source_group=ref["source_group"],
            class_id=ref["class_id"],
            binary_label=ref["binary_label"],
            original_class=ref["original_class"],
            original_class_id=ref["original_class_id"],
            effective_class=ref["effective_class"],
            metadata=meta,
        )


class SwinEightClassPreproc31Res224Collator:
    """Validate labelrev1 + Section 3.1 + 224x224 + Temporal50 + Spatial provenance."""

    def __init__(self, *, mode=CANONICAL_MODE):
        preproc.validate_mode(mode)
        self.mode = mode
        self.revision = labels.LabelRevision()

    def __call__(self, items):
        need(bool(items) and len({x["split"] for x in items}) == 1, "Empty/mixed splits")
        split = items[0]["split"]
        need(split in ("train", "validation"), "Only train/validation accepted")
        need(len({x["video_id"] for x in items}) == len(items), "Duplicate IDs in batch")
        for item in items:
            ref = self.revision.record(item["video_id"], split)
            m = item["metadata"]
            x = item["tensor"]
            need(
                all(
                    item[k] == ref[k]
                    for k in (
                        "class_id",
                        "binary_label",
                        "original_class",
                        "original_class_id",
                        "effective_class",
                        "source_group",
                        "split",
                    )
                ),
                "Label/split provenance mismatch",
            )
            need(
                isinstance(x, torch.Tensor)
                and x.device.type == "cpu"
                and x.dtype == torch.float32
                and tuple(x.shape) == (3, FRAMES, HEIGHT, WIDTH)
                and x.is_contiguous()
                and torch.isfinite(x).all().item(),
                "Invalid 224x224 tensor in Collator",
            )
            need(
                m["data_version"] == labels.VERSION
                and m["label_revision_sha256"] == labels.MANIFEST_SHA
                and m["label_patch_sha256"] == labels.PATCH_SHA
                and m["source_sha256"] == ref["source_sha256"]
                and m["source_size_bytes"] == ref["source_size_bytes"]
                and m["tensor_sha256"] == tensor_sha(x)
                and m["resize_output_hw"] == [HEIGHT, WIDTH],
                "Source/revision/tensor/resize metadata mismatch",
            )
            p_meta = m.get("preprocessing", {})
            need(
                p_meta.get("version") == preproc.VERSION
                and p_meta.get("policy_sha256") == preproc.POLICY_SHA
                and p_meta.get("mode") == self.mode
                and p_meta.get("applied_at_native_resolution") == [240, 320],
                "Section 3.1 preprocessing metadata mismatch",
            )
            if split == "train":
                need(
                    m["temporal_sampling_version"] == sampling.VERSION
                    and m["temporal_seed"] == SEED
                    and tuple(m["selected_indices"])
                    == sampling.indices(m["frame_count"], SEED, m["epoch_index"], item["video_id"]),
                    "Temporal sampling mismatch",
                )
                expected_spatial = dict(
                    version=aug224.VERSION,
                    policy_sha256=aug224.POLICY_SHA,
                    seed=SEED,
                    epoch_index=m["epoch_index"],
                    video_id=item["video_id"],
                    parameters=aug224.parameters(SEED, m["epoch_index"], item["video_id"]),
                )
                need(m.get("spatial_augmentation") == expected_spatial, "224x224 spatial augmentation mismatch")
            else:
                need("spatial_augmentation" not in m, "Validation spatial metadata forbidden")
                need(
                    m["input_contract_sha256"] is None
                    and m["fixed_uniform_tensor_match_claimed"] is False,
                    "224x224 must not claim 120x160 raw-pixel contract",
                )

        if split == "train":
            need(len({x["metadata"]["epoch_index"] for x in items}) == 1, "Mixed epochs")
        out = dict(
            tensor=torch.stack([x["tensor"] for x in items]),
            targets=torch.tensor([x["class_id"] for x in items], dtype=torch.long),
            binary_targets=torch.tensor([x["binary_label"] for x in items], dtype=torch.long),
            records=[
                {
                    k: deepcopy(x[k])
                    for k in (
                        "video_id",
                        "original_class",
                        "original_class_id",
                        "effective_class",
                        "source_group",
                        "split",
                        "metadata",
                    )
                }
                for x in items
            ],
            task="basketball51_eight_class",
            data_version=labels.VERSION,
            label_revision_sha256=labels.MANIFEST_SHA,
            pixel_contract_parent_sha256=labels.f.CONTRACT_SHA256,
            preprocessing_version=preproc.VERSION,
            preprocessing_policy_sha256=preproc.POLICY_SHA,
            preprocessing_mode=self.mode,
            input_resolution_hw=[HEIGHT, WIDTH],
            input_contract_sha256=None,
            fixed_uniform_tensor_match_claimed=False,
        )
        if split == "train":
            out["temporal_sampling_version"] = sampling.VERSION
            out["spatial_policy_sha256"] = aug224.POLICY_SHA
        return out


class SwinEightClassPreproc31Res224EpochStream(BaseStream):
    """Epoch-aware spawn stream setting train epoch before worker spawn."""

    def __init__(self, datasets, plan, state_getter, *, workers=2):
        need(
            plan["seed"] == SEED
            and plan["temporal_sampling"] == sampling.POLICY
            and plan["spatial_augmentation"] == aug224.POLICY,
            "Sampling/spatial 224x224 policy mismatch",
        )
        labels.require_revision_identity(plan)
        preproc_data.require_preproc_identity(plan, expected_mode=CANONICAL_MODE)
        super().__init__(
            datasets,
            plan,
            state_getter,
            collate=SwinEightClassPreproc31Res224Collator(mode=CANONICAL_MODE),
            workers=workers,
        )

    def __call__(self, split, index):
        state = self.state_getter()
        if (state["epoch"], split) != self.key:
            self.datasets[split].set_epoch(state["epoch"])
        batch = super().__call__(split, index)
        if split == "train":
            need(all(r["metadata"]["epoch_index"] == state["epoch"] for r in batch["records"]), "Stale worker epoch")
        return batch
