"""Zero-test-access raw-pixel dataset and collator for Option-1 clip-level random split.

Delegates every file open and video decode to the frozen `FoundationScope` (train or validation only)
and frozen `aca_net_v1.data.decode_uniform50` + `normalize_rgb`, asserting bit-for-bit equality
with every clip's pinned historical `tensor_sha256`.
"""
import copy
import hashlib

import torch
from torch.utils.data import Dataset

from development.aca_net_v1 import data as baseline
from development.adjudicated_input_v1 import adapter as labels
from . import split_policy

FRAMES = baseline.FRAMES
HEIGHT = baseline.HEIGHT
WIDTH = baseline.WIDTH
need = labels.need


def tensor_sha(tensor):
    return hashlib.sha256(tensor.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


class Option1RandomSplitDataset(Dataset):
    """Production dataset matching historical VerifiedDataset(source_root, split, ids, reference)."""

    def __init__(self, source_root, split, ids, reference):
        need(split in ("train", "validation"), "Only train/validation accepted")
        self.split = split
        self.revision = labels.LabelRevision()
        self.opt1 = split_policy.build_option1_split(self.revision)
        expected_ids = tuple(self.opt1[split + "_ids"])
        requested = tuple(ids)
        need(len(requested) == len(set(requested)), "Duplicate requested IDs")
        need(set(requested) <= set(expected_ids), "ID outside Option-1 assigned split")
        need(reference == self.opt1["reference"], "Reference metadata differs from Option-1 split")
        self._ids = requested

        # Two frozen FoundationScopes (train and validation ONLY) — test/excluded are impossible to open.
        orig_train_req = [v for v in requested if self.opt1["reference"][v]["original_audit_split"] == "train"]
        orig_val_req = [v for v in requested if self.opt1["reference"][v]["original_audit_split"] == "validation"]
        self._scopes = {}
        if orig_train_req:
            self._scopes["train"] = labels.f.FoundationScope(
                source_root=source_root, split="train", video_ids=orig_train_req
            )
        if orig_val_req:
            self._scopes["validation"] = labels.f.FoundationScope(
                source_root=source_root, split="validation", video_ids=orig_val_req
            )

    def __len__(self):
        return len(self._ids)

    def __getitem__(self, index):
        vid = self._ids[index]
        ref_opt1 = self.opt1["reference"][vid]
        need(ref_opt1["split"] == self.split, "Cross-split Option-1 access")
        orig_split = ref_opt1["original_audit_split"]
        need(orig_split in ("train", "validation"), "Invalid original_audit_split")
        ref = self.revision.record(vid, orig_split)
        scope = self._scopes[orig_split]

        source_sha = baseline.guarded_source_sha256(scope, vid)
        need(source_sha == ref["source_sha256"], "Source SHA changed before decode")
        rgb, meta, row = baseline.decode_uniform50(scope, vid)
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
            "Invalid decoded tensor",
        )
        t_sha = tensor_sha(tensor)
        need(t_sha == ref["tensor_sha256"], "Decoded raw tensor deviated from historical baseline SHA")
        meta = dict(
            meta,
            times_are_nominal_index_over_fps_not_verified_pts=True,
            input_contract_sha256=labels.f.CONTRACT_SHA256,
            data_version=labels.VERSION,
            label_revision_sha256=labels.MANIFEST_SHA,
            label_patch_sha256=labels.PATCH_SHA,
            source_sha256=source_sha,
            tensor_sha256=t_sha,
            split_schema=split_policy.SPLIT_SCHEMA,
            split_seed=split_policy.SPLIT_SEED,
            split_sha256=self.opt1["split_sha256"],
            original_audit_split=orig_split,
        )
        return dict(
            tensor=tensor,
            video_id=vid,
            split=self.split,
            original_audit_split=orig_split,
            source_group=ref["source_group"],
            class_id=ref["class_id"],
            binary_label=ref["binary_label"],
            original_class=ref["original_class"],
            original_class_id=ref["original_class_id"],
            effective_class=ref["effective_class"],
            metadata=meta,
        )


class Option1RandomSplitCollator:
    """Validate labelrev1 + raw pixel contract + Option-1 split provenance per batch."""

    def __init__(self):
        self.revision = labels.LabelRevision()
        self.opt1 = split_policy.build_option1_split(self.revision)

    def __call__(self, items):
        need(bool(items) and len({x["split"] for x in items}) == 1, "Empty/mixed splits")
        split = items[0]["split"]
        need(split in ("train", "validation"), "Only train/validation accepted")
        need(len({x["video_id"] for x in items}) == len(items), "Duplicate IDs in batch")
        for item in items:
            vid = item["video_id"]
            ref_opt1 = self.opt1["reference"].get(vid)
            need(ref_opt1 is not None and ref_opt1["split"] == split, "Unknown or cross-split Option-1 ID")
            orig_split = ref_opt1["original_audit_split"]
            ref = self.revision.record(vid, orig_split)
            m = item["metadata"]
            x = item["tensor"]
            need(
                item["original_audit_split"] == orig_split
                and all(
                    item[k] == ref[k]
                    for k in (
                        "class_id",
                        "binary_label",
                        "original_class",
                        "original_class_id",
                        "effective_class",
                        "source_group",
                    )
                ),
                "Label or provenance mismatch in Option1RandomSplitCollator",
            )
            need(
                isinstance(x, torch.Tensor)
                and x.device.type == "cpu"
                and x.dtype == torch.float32
                and tuple(x.shape) == (3, FRAMES, HEIGHT, WIDTH)
                and x.is_contiguous()
                and torch.isfinite(x).all().item(),
                "Invalid tensor in Option1RandomSplitCollator",
            )
            need(
                m["data_version"] == labels.VERSION
                and m["label_revision_sha256"] == labels.MANIFEST_SHA
                and m["label_patch_sha256"] == labels.PATCH_SHA
                and m["input_contract_sha256"] == labels.f.CONTRACT_SHA256
                and m["source_sha256"] == ref["source_sha256"]
                and m["source_size_bytes"] == ref["source_size_bytes"]
                and m["tensor_sha256"] == ref["tensor_sha256"] == tensor_sha(x)
                and m["split_schema"] == split_policy.SPLIT_SCHEMA
                and m["split_seed"] == split_policy.SPLIT_SEED
                and m["split_sha256"] == self.opt1["split_sha256"],
                "Batch metadata or raw tensor SHA mismatch",
            )
        return dict(
            tensor=torch.stack([x["tensor"] for x in items]),
            targets=torch.tensor([x["class_id"] for x in items], dtype=torch.long),
            binary_targets=torch.tensor([x["binary_label"] for x in items], dtype=torch.long),
            records=[
                {
                    k: copy.deepcopy(x[k])
                    for k in (
                        "video_id",
                        "original_class",
                        "original_class_id",
                        "effective_class",
                        "source_group",
                        "split",
                        "original_audit_split",
                        "metadata",
                    )
                }
                for x in items
            ],
            data_version=labels.VERSION,
            label_revision_sha256=labels.MANIFEST_SHA,
            label_patch_sha256=labels.PATCH_SHA,
            pixel_contract_parent_sha256=labels.f.CONTRACT_SHA256,
            input_contract_sha256=labels.f.CONTRACT_SHA256,
            split_schema=split_policy.SPLIT_SCHEMA,
            split_seed=split_policy.SPLIT_SEED,
            split_sha256=self.opt1["split_sha256"],
            test_records_included=False,
        )
