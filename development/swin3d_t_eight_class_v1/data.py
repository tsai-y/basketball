"""Eight-class data adapter reusing audited Temporal50 + clip_flip_color_light_v2 on train
and frozen uniform 50-frame raw 120x160 on validation (Game-Grouped 70:15:15, labelrev1, zero test).
"""
from copy import deepcopy

import torch

from development.aca_binary_v1.runtime import EpochStream as BaseStream
from development.aca_eight_class_data_v1.gpu_readiness import tensor_sha
from development.aca_spatial_v1 import augment
from development.aca_spatial_v1.data import SpatialDataset
from development.aca_temporal_v1 import sampling
from development.adjudicated_input_v1 import adapter as labels

SEED = 20261024
need = labels.need


class SwinEightClassSpatialDataset(SpatialDataset):
    """Exact train Temporal50+Spatial / val frozen-uniform50 dataset emitting 8-class & binary targets."""
    pass


class SwinEightClassSpatialCollator:
    """Validate labelrev1 + Temporal50 + Spatial provenance and emit 8-class `targets` (0..7)."""

    def __init__(self):
        self.val_delegate = labels.AdjudicatedCollator()
        self.revision = self.val_delegate.revision

    def __call__(self, items):
        need(bool(items) and len({x["split"] for x in items}) == 1, "Empty/mixed splits")
        split = items[0]["split"]
        need(split in ("train", "validation"), "Only train/validation accepted")
        if split == "validation":
            need(
                all("spatial_augmentation" not in x["metadata"] for x in items),
                "Validation spatial metadata forbidden",
            )
            return self.val_delegate(items)

        need(len({x["video_id"] for x in items}) == len(items), "Duplicate IDs in batch")
        for item in items:
            ref = self.revision.record(item["video_id"], "train")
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
                and tuple(x.shape) == (3, 50, 120, 160)
                and x.is_contiguous()
                and torch.isfinite(x).all().item(),
                "Invalid tensor in SwinEightClassSpatialCollator",
            )
            need(
                m["data_version"] == labels.VERSION
                and m["label_revision_sha256"] == labels.MANIFEST_SHA
                and m["label_patch_sha256"] == labels.PATCH_SHA
                and m["source_sha256"] == ref["source_sha256"]
                and m["source_size_bytes"] == ref["source_size_bytes"],
                "Source/revision metadata mismatch",
            )
            need(
                m["temporal_sampling_version"] == sampling.VERSION
                and m["temporal_seed"] == SEED
                and tuple(m["selected_indices"])
                == sampling.indices(m["frame_count"], SEED, m["epoch_index"], item["video_id"]),
                "Temporal sampling identity mismatch",
            )
            expected_spatial = dict(
                version=augment.VERSION,
                policy_sha256=augment.POLICY_SHA,
                seed=SEED,
                epoch_index=m["epoch_index"],
                video_id=item["video_id"],
                parameters=augment.parameters(SEED, m["epoch_index"], item["video_id"]),
            )
            need(m.get("spatial_augmentation") == expected_spatial, "Spatial augmentation identity mismatch")
            need(
                m["tensor_sha256"] == tensor_sha(x)
                and m["fixed_uniform_reference_tensor_sha256"] == ref["tensor_sha256"]
                and m["fixed_uniform_tensor_match_claimed"] is False
                and m["input_contract_sha256"] is None,
                "Dynamic tensor identity mismatch",
            )
        need(len({x["metadata"]["epoch_index"] for x in items}) == 1, "Mixed epochs")
        return dict(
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
            temporal_sampling_version=sampling.VERSION,
            spatial_policy_sha256=augment.POLICY_SHA,
        )


class SwinEightClassEpochStream(BaseStream):
    """Epoch-aware spawn stream setting train dataset epoch before each worker spawn."""

    def __init__(self, datasets, plan, state_getter, *, workers=2):
        need(
            plan["seed"] == SEED
            and plan["temporal_sampling"] == sampling.POLICY
            and plan["spatial_augmentation"] == augment.POLICY,
            "Sampling/spatial policy mismatch",
        )
        labels.require_revision_identity(plan)
        super().__init__(datasets, plan, state_getter, collate=SwinEightClassSpatialCollator(), workers=workers)

    def __call__(self, split, index):
        state = self.state_getter()
        if (state["epoch"], split) != self.key:
            self.datasets[split].set_epoch(state["epoch"])
        batch = super().__call__(split, index)
        if split == "train":
            need(all(r["metadata"]["epoch_index"] == state["epoch"] for r in batch["records"]), "Stale worker epoch")
        return batch
