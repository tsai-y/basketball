"""Seed20261025 native-240x320 Section 3.1 + R(2+1)D-18 K400 normalization data adapter (strict s25)."""
from __future__ import annotations

from copy import deepcopy
import torch
from torch.utils.data import Dataset

from development.aca_binary_v1.runtime import EpochStream as BaseStream
from development.aca_eight_class_data_v1.gpu_readiness import tensor_sha
from development.aca_net_v1 import data as baseline
from development.aca_preproc_v1 import data as preproc_data
from development.aca_preproc_v1 import preproc
from development.aca_temporal_v1 import sampling
from development.adjudicated_input_v1 import adapter as labels
from development.r2plus1d_18_eight_class_exp7a_v1 import augment as aug_r2p1d
from development.swin3d_t_eight_class_exp5c_native240x320_v1.data import (
    CANONICAL_MODE,
    FRAMES,
    HEIGHT,
    WIDTH,
    decode_stratified50_preproc_native240x320,
    decode_uniform50_preproc_native240x320,
)

SEED = 20261025
need = labels.need


class R2Plus1D18Preproc31Native240x320Seed25Dataset(Dataset):
    """Top-level picklable Dataset for Exp 7A-s25 (strictly SEED=20261025, native 240x320)."""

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
            rgb, meta, row = decode_uniform50_preproc_native240x320(self.scope, vid, mode=self.mode)
            need(
                row["original_class"] == ref["original_class"]
                and row["source_group"] == ref["source_group"],
                "Source provenance mismatch",
            )
            tensor = aug_r2p1d.normalize_rgb_240x320(rgb)
            need(
                tuple(tensor.shape) == (3, FRAMES, HEIGHT, WIDTH)
                and tensor.dtype == torch.float32
                and tensor.device.type == "cpu"
                and tensor.is_contiguous()
                and torch.isfinite(tensor).all().item(),
                "Invalid R(2+1)D 240x320 validation tensor",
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
        rgb, meta, row = decode_stratified50_preproc_native240x320(self.scope, vid, SEED, self.epoch, mode=self.mode)
        need(
            row["original_class"] == ref["original_class"]
            and row["source_group"] == ref["source_group"],
            "Source provenance mismatch",
        )
        tensor, spatial = aug_r2p1d.transform_240x320(rgb, "train", SEED, self.epoch, vid)
        need(
            tuple(tensor.shape) == (3, FRAMES, HEIGHT, WIDTH)
            and tensor.dtype == torch.float32
            and tensor.device.type == "cpu"
            and tensor.is_contiguous()
            and torch.isfinite(tensor).all().item(),
            "Invalid R(2+1)D 240x320 train tensor",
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


class R2Plus1D18Preproc31Native240x320Seed25Collator:
    """Validate labelrev1 + Section 3.1 + native 240x320 + Temporal50(s25) + Spatial(s25) provenance."""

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
                "Invalid R(2+1)D 240x320 tensor in Collator",
            )
            need(
                m["data_version"] == labels.VERSION
                and m["label_revision_sha256"] == labels.MANIFEST_SHA
                and m["label_patch_sha256"] == labels.PATCH_SHA
                and m["source_sha256"] == ref["source_sha256"]
                and m["source_size_bytes"] == ref["source_size_bytes"]
                and m["tensor_sha256"] == tensor_sha(x)
                and m["resize_output_hw"] == [HEIGHT, WIDTH]
                and m["resize_interpolation"] == "none_native_240x320",
                "Source/revision/tensor/native240x320 metadata mismatch",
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
                    "Temporal sampling mismatch (must be seed=20261025)",
                )
                expected_spatial = dict(
                    version=aug_r2p1d.VERSION,
                    policy_sha256=aug_r2p1d.POLICY_SHA,
                    seed=SEED,
                    epoch_index=m["epoch_index"],
                    video_id=item["video_id"],
                    parameters=aug_r2p1d.parameters(SEED, m["epoch_index"], item["video_id"]),
                )
                need(m.get("spatial_augmentation") == expected_spatial, "R(2+1)D s25 spatial augmentation mismatch")
            else:
                need("spatial_augmentation" not in m, "Validation spatial metadata forbidden")
                need(
                    m["input_contract_sha256"] is None
                    and m["fixed_uniform_tensor_match_claimed"] is False,
                    "Native 240x320 must not claim 120x160 raw-pixel contract",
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
            out["spatial_policy_sha256"] = aug_r2p1d.POLICY_SHA
            out["seed"] = SEED
        return out


class R2Plus1D18Preproc31Native240x320Seed25EpochStream(BaseStream):
    """Epoch-aware spawn stream for Exp 7A-s25 (strictly plan['seed'] == 20261025)."""

    def __init__(self, datasets, plan, state_getter, *, workers=2):
        need(
            plan["seed"] == SEED
            and plan["temporal_sampling"] == sampling.POLICY
            and plan["spatial_augmentation"] == aug_r2p1d.POLICY,
            "Sampling/spatial Exp 7A-s25 policy mismatch",
        )
        labels.require_revision_identity(plan)
        preproc_data.require_preproc_identity(plan, expected_mode=CANONICAL_MODE)
        super().__init__(
            datasets,
            plan,
            state_getter,
            collate=R2Plus1D18Preproc31Native240x320Seed25Collator(mode=CANONICAL_MODE),
            workers=workers,
        )

    def __call__(self, split, index):
        state = self.state_getter()
        if (state["epoch"], split) != self.key:
            self.datasets[split].set_epoch(state["epoch"])
        batch = super().__call__(split, index)
        if split == "train":
            need(all(r["metadata"]["epoch_index"] == state["epoch"] for r in batch["records"]), "Stale worker epoch")
            need(all(r["metadata"]["temporal_seed"] == SEED for r in batch["records"]), "Stale worker temporal_seed")
        return batch
