"""Deterministic clip-level stratified random split strictly inside original train+validation (8,739 clips).

Preserves exact per-class train (7,192) and validation (1,547) counts of `labelrev1`
while mixing clips from the same 42 NBA games across train and validation.
Test split (1,539 clips) and excluded clips are strictly never included or opened.
"""
from collections import Counter
from copy import deepcopy
import hashlib
import json
import random

from development.adjudicated_input_v1 import adapter as labels

SPLIT_SCHEMA = "aca_random_split_option1_trainval_only_v1"
SPLIT_SEED = 20261202
need = labels.need


def _canonical_sha256(obj):
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def build_option1_split(revision=None):
    """Build deterministic clip-level stratified random split over the pinned 8,739 train+val IDs."""
    rev = labels.LabelRevision() if revision is None else revision
    orig_train = tuple(rev.ids("train"))
    orig_val = tuple(rev.ids("validation"))
    need(len(orig_train) == 7192 and len(orig_val) == 1547, "Unexpected labelrev1 split sizes")
    orig_all = set(orig_train) | set(orig_val)
    need(len(orig_all) == 8739 and set(orig_train).isdisjoint(set(orig_val)), "Corrupted labelrev1 IDs")

    orig_split_by_id = {v: "train" for v in orig_train}
    orig_split_by_id.update({v: "validation" for v in orig_val})

    # Compute exact per-class counts in historical grouped train/validation under labelrev1.
    orig_train_cls = Counter()
    orig_val_cls = Counter()
    by_class = {c: [] for c in range(8)}
    for vid in sorted(orig_all):
        osplit = orig_split_by_id[vid]
        rec = rev.record(vid, osplit)
        cid = rec["class_id"]
        by_class[cid].append(vid)
        if osplit == "train":
            orig_train_cls[cid] += 1
        else:
            orig_val_cls[cid] += 1

    new_train = []
    new_val = []
    for cid in range(8):
        pool = list(by_class[cid])
        need(len(pool) == orig_train_cls[cid] + orig_val_cls[cid], f"Class {cid} total mismatch")
        rng = random.Random(SPLIT_SEED + cid)
        rng.shuffle(pool)
        n_tr = orig_train_cls[cid]
        new_train.extend(pool[:n_tr])
        new_val.extend(pool[n_tr:])

    new_train.sort()
    new_val.sort()
    new_train_set = set(new_train)
    new_val_set = set(new_val)
    need(len(new_train) == 7192 and len(new_val) == 1547, "Option-1 split count mismatch")
    need(len(new_train_set) == 7192 and len(new_val_set) == 1547, "Duplicate IDs in Option-1 split")
    need(new_train_set.isdisjoint(new_val_set), "Train/val overlap in Option-1 split")
    need((new_train_set | new_val_set) == orig_all, "Option-1 universe differs from labelrev1 train+val")

    # Verify exact per-class count preservation.
    new_train_cls = Counter(rev.record(v, orig_split_by_id[v])["class_id"] for v in new_train)
    new_val_cls = Counter(rev.record(v, orig_split_by_id[v])["class_id"] for v in new_val)
    need(new_train_cls == orig_train_cls and new_val_cls == orig_val_cls, "Per-class counts drifted")

    reference = {}
    train_games = set()
    val_games = set()
    moved_orig_val_to_train = 0
    moved_orig_train_to_val = 0
    for assigned_split, id_list in (("train", new_train), ("validation", new_val)):
        for vid in id_list:
            osplit = orig_split_by_id[vid]
            base_ref = deepcopy(rev._manifest["reference"][vid])
            base_ref["original_audit_split"] = osplit
            base_ref["split"] = assigned_split
            reference[vid] = base_ref
            sg = base_ref["source_group"]
            if assigned_split == "train":
                train_games.add(sg)
                if osplit == "validation":
                    moved_orig_val_to_train += 1
            else:
                val_games.add(sg)
                if osplit == "train":
                    moved_orig_train_to_val += 1

    split_identity = {
        "split_schema": SPLIT_SCHEMA,
        "split_seed": SPLIT_SEED,
        "train_ids": new_train,
        "validation_ids": new_val,
    }
    split_sha256 = _canonical_sha256(split_identity)

    return {
        "split_schema": SPLIT_SCHEMA,
        "split_seed": SPLIT_SEED,
        "split_sha256": split_sha256,
        "test_records_included": False,
        "train_ids": new_train,
        "validation_ids": new_val,
        "reference": reference,
        "diagnostics": {
            "total_clips": 8739,
            "train_count": len(new_train),
            "validation_count": len(new_val),
            "per_class_train": {labels.CLASSES[c]: int(new_train_cls[c]) for c in range(8)},
            "per_class_validation": {labels.CLASSES[c]: int(new_val_cls[c]) for c in range(8)},
            "source_groups_total_in_trainval": len(train_games | val_games),
            "source_groups_in_option1_train": len(train_games),
            "source_groups_in_option1_validation": len(val_games),
            "source_groups_shared_across_train_and_val": len(train_games & val_games),
            "moved_orig_val_to_option1_train": moved_orig_val_to_train,
            "moved_orig_train_to_option1_val": moved_orig_train_to_val,
        },
    }


def require_option1_identity(obj, expected_sha=None):
    need(obj.get("split_schema") == SPLIT_SCHEMA, "Wrong Option-1 split_schema")
    need(obj.get("split_seed") == SPLIT_SEED, "Wrong Option-1 split_seed")
    need(obj.get("test_records_included") is False, "Test records must never be included")
    if expected_sha is not None:
        need(obj.get("split_sha256") == expected_sha, "Option-1 split_sha256 mismatch")
