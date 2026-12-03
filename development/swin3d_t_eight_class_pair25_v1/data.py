"""Seed20261025 8-class paired dataset supporting both `bypass` (raw) and `median_clahe` (Section 3.1).

Zero test access; strict Game-Grouped 70:15:15 (`labelrev1`).
"""
from copy import deepcopy

import torch
from torch.utils.data import Dataset

from development.aca_binary_v1.runtime import EpochStream as BaseStream
from development.aca_eight_class_data_v1.gpu_readiness import tensor_sha
from development.aca_net_v1 import data as baseline
from development.aca_preproc_v1 import data as preproc_data
from development.aca_preproc_v1 import preproc
from development.aca_spatial_v1 import augment
from development.aca_temporal_v1 import sampling
from development.adjudicated_input_v1 import adapter as labels
from development.swin3d_t_eight_class_preproc31_v1.data import decode_stratified50_preproc

SEED = 20261025
FRAMES = baseline.FRAMES
HEIGHT = baseline.HEIGHT
WIDTH = baseline.WIDTH
need = labels.need


class SwinEightClassSeed25Dataset(Dataset):
    """Unified seed20261025 dataset for `mode='bypass'` (raw) and `mode='median_clahe'` (Section 3.1)."""

    def __init__(self, source_root, split, ids, reference, *, mode="bypass"):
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
            rgb, meta, row = preproc_data.decode_uniform50_preproc(self.scope, vid, mode=self.mode)
            need(
                row["original_class"] == ref["original_class"]
                and row["source_group"] == ref["source_group"],
                "Source provenance mismatch",
            )
            tensor = baseline.normalize_rgb(rgb)
            need(
                tuple(tensor.shape) == (3, FRAMES, HEIGHT, WIDTH)
                and tensor.dtype == torch.float32
                and tensor.device.type == "cpu"
                and tensor.is_contiguous()
                and torch.isfinite(tensor).all().item(),
                "Invalid validation tensor",
            )
            t_sha = tensor_sha(tensor)
            if self.mode == "bypass":
                need(t_sha == ref["tensor_sha256"], "Bypass validation tensor deviated from frozen SHA")
            meta["preprocessing"]["order_relative_to_spatial_aug"] = (
                "bypass_raw_then_resize120x160_val_no_aug"
                if self.mode == "bypass"
                else "preproc_3_1_native320x240_then_resize120x160_val_no_aug"
            )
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
        rgb, meta, row = decode_stratified50_preproc(self.scope, vid, SEED, self.epoch, mode=self.mode)
        need(
            row["original_class"] == ref["original_class"]
            and row["source_group"] == ref["source_group"],
            "Source provenance mismatch",
        )
        tensor, spatial = augment.transform(rgb, "train", SEED, self.epoch, vid)
        need(
            tuple(tensor.shape) == (3, FRAMES, HEIGHT, WIDTH)
            and tensor.dtype == torch.float32
            and tensor.device.type == "cpu"
            and tensor.is_contiguous()
            and torch.isfinite(tensor).all().item(),
            "Invalid train tensor",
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


class SwinEightClassSeed25Collator:
    """Validate labelrev1 + seed20261025 Temporal50 + Spatial + preprocessing mode."""

    def __init__(self, *, mode="bypass"):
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
                "Invalid tensor in collator",
            )
            need(
                m["data_version"] == labels.VERSION
                and m["label_revision_sha256"] == labels.MANIFEST_SHA
                and m["label_patch_sha256"] == labels.PATCH_SHA
                and m["source_sha256"] == ref["source_sha256"]
                and m["source_size_bytes"] == ref["source_size_bytes"]
                and m["tensor_sha256"] == tensor_sha(x),
                "Source/revision/tensor metadata mismatch",
            )
            p_meta = m.get("preprocessing", {})
            need(
                p_meta.get("version") == preproc.VERSION
                and p_meta.get("policy_sha256") == preproc.POLICY_SHA
                and p_meta.get("mode") == self.mode
                and p_meta.get("applied_at_native_resolution") == [240, 320],
                "Preprocessing metadata mismatch",
            )
            if split == "train":
                need(
                    m["temporal_sampling_version"] == sampling.VERSION
                    and m["temporal_seed"] == SEED
                    and tuple(m["selected_indices"])
                    == sampling.indices(m["frame_count"], SEED, m["epoch_index"], item["video_id"]),
                    "Seed25 temporal sampling mismatch",
                )
                expected_spatial = dict(
                    version=augment.VERSION,
                    policy_sha256=augment.POLICY_SHA,
                    seed=SEED,
                    epoch_index=m["epoch_index"],
                    video_id=item["video_id"],
                    parameters=augment.parameters(SEED, m["epoch_index"], item["video_id"]),
                )
                need(m.get("spatial_augmentation") == expected_spatial, "Seed25 spatial augmentation mismatch")
            else:
                need("spatial_augmentation" not in m, "Validation spatial metadata forbidden")
                if self.mode == "bypass":
                    need(m["tensor_sha256"] == ref["tensor_sha256"], "Bypass val tensor SHA mismatch")
                else:
                    need(
                        m["input_contract_sha256"] is None
                        and m["fixed_uniform_tensor_match_claimed"] is False,
                        "Non-bypass must not claim raw-pixel contract",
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
            input_contract_sha256=None,
            fixed_uniform_tensor_match_claimed=False,
        )
        if split == "train":
            out["temporal_sampling_version"] = sampling.VERSION
            out["spatial_policy_sha256"] = augment.POLICY_SHA
            out["spatial_seed"] = SEED
        return out


class SwinEightClassSeed25RawDataset(SwinEightClassSeed25Dataset):
    def __init__(self, source_root, split, ids, reference):
        super().__init__(source_root, split, ids, reference, mode="bypass")


class SwinEightClassSeed25Preproc31Dataset(SwinEightClassSeed25Dataset):
    def __init__(self, source_root, split, ids, reference):
        super().__init__(source_root, split, ids, reference, mode="median_clahe")


class _Seed25EpochStreamBase(BaseStream):
    MODE = "bypass"

    def __init__(self, datasets, plan, state_getter, *, workers=2):
        need(
            plan["seed"] == SEED
            and plan["temporal_sampling"] == sampling.POLICY
            and plan["spatial_augmentation"] == augment.POLICY
            and plan["preprocessing_mode"] == self.MODE,
            "Seed25 sampling/spatial/preproc policy mismatch",
        )
        labels.require_revision_identity(plan)
        super().__init__(
            datasets,
            plan,
            state_getter,
            collate=SwinEightClassSeed25Collator(mode=self.MODE),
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


class SwinEightClassSeed25RawEpochStream(_Seed25EpochStreamBase):
    MODE = "bypass"


class SwinEightClassSeed25Preproc31EpochStream(_Seed25EpochStreamBase):
    MODE = "median_clahe"


DATASET_BY_MODE = {
    "bypass": SwinEightClassSeed25RawDataset,
    "median_clahe": SwinEightClassSeed25Preproc31Dataset,
}
STREAM_BY_MODE = {
    "bypass": SwinEightClassSeed25RawEpochStream,
    "median_clahe": SwinEightClassSeed25Preproc31EpochStream,
}
