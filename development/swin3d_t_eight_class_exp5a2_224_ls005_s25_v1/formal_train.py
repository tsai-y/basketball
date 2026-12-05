"""Isolated Exp 5A-2A seed20261025 paired confirmation launcher (224x224 + Section 3.1 + LS=0.05).

Direct paired confirmation against `swin3d_t_eight_class_preproc31_spatial_seed20261025_labelrev1_v1`
(`plan_sha256 = fcf7fe57f5aaf51ed1fa2785b1aa67af7b86017f26ae7b0ac7a10af44604d814`),
following Exp 5A-2A's clear Rule 1 + Rule 2 win on seed20261024 (`0.751244 / 76.92% / 0.7067`).
"""
from __future__ import annotations

import argparse
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import torch
import torchvision

from development.aca_eight_class_data_v1 import formal_train as baseline_formal
from development.aca_eight_class_data_v1 import loop_core
from development.aca_eight_class_data_v1 import training_runtime as base_runtime
from development.aca_preproc_v1 import data as preproc_data
from development.aca_reconstruction_v2 import engine as aca_engine
from development.aca_reconstruction_v2 import formal_train as original
from development.aca_reconstruction_v2 import training_runtime as runtime
from development.aca_spatial_pair_v1 import formal_train as gpu_policy_mod
from development.aca_temporal_v1 import sampling
from development.adjudicated_input_v1 import adapter as labels
from development.swin3d_t_binary50_spatial_224_v1 import augment as aug224
from development.swin3d_t_eight_class_exp5a2_224_ls005_v1 import formal_train as s24_exp5a2
from . import data as s25_data
from . import model as s25_model

ROOT = labels.f.ROOT
CURRENT = labels.CURRENT
RUN = CURRENT / "swin3d_t_eight_class_preproc31_exp5a2_224_ls005_seed20261025_labelrev1_v1"
PARENT_S25_P31_RUN = CURRENT / "swin3d_t_eight_class_preproc31_spatial_seed20261025_labelrev1_v1"
PARENT_S25_P31_PLAN_SHA = "fcf7fe57f5aaf51ed1fa2785b1aa67af7b86017f26ae7b0ac7a10af44604d814"
S24_EXP5A2_RUN = s24_exp5a2.RUN
S24_EXP5A2_PLAN_SHA = "1729142f1d5fed632124b168fc45dfef60b6ae45705b3724a9d47ddd7b075e0f"
VERIFY_REPORT = CURRENT / "swin3d_t_eight_class_exp5a2_224_ls005_s25_verify_20261205_v1/verify_report.json"
EXECUTION_SCHEMA = "swin3d_t_eight_class_exp5a2_224_ls005_s25_formal_v1"
CANONICAL_MODE = s25_data.CANONICAL_MODE
TRAIN_LABEL_SMOOTHING = 0.05
VAL_LABEL_SMOOTHING = 0.0
need = original.need


def _build_preregistered_confirmation_s25() -> dict:
    s25_summary = original.read(PARENT_S25_P31_RUN / "summary.json")
    sv = s25_summary["selected_validation"]
    base_ce = float(sv["ce"])
    base_acc = float(sv["accuracy"])
    base_macro_f1 = float(sv["macro_f1"])
    return {
        "direct_baseline_run_s25": str(PARENT_S25_P31_RUN),
        "direct_baseline_summary_sha256_s25": original.sha(PARENT_S25_P31_RUN / "summary.json"),
        "direct_baseline_metrics_s25": {
            "val_ce": base_ce,
            "eight_class_accuracy": base_acc,
            "eight_class_macro_f1": base_macro_f1,
        },
        "epoch_selection_metric": "lowest_full_unsmoothed_eight_class_validation_ce",
        "precedence": (
            "preregistered_promotion numeric thresholds on seed20261025 (rule_1 or rule_2 on Val CE, "
            "Macro-F1, and 8-class Accuracy) govern dual-seed promotion to new 8-class champion baseline; "
            "mp0/mp1 zone and exact recall are mandatory diagnostic disclosures."
        ),
        "thresholds": {
            "rule_1_val_ce_lt": base_ce,
            "rule_1_macro_f1_gt": base_macro_f1,
            "rule_2_val_ce_le": round(base_ce + 0.0050, 6),
            "rule_2_macro_f1_ge": round(base_macro_f1 + 0.0100, 6),
            "rule_2_accuracy_ge": base_acc,
        },
    }


def verify_checkpoint_identity(raw_payload, plan):
    need(isinstance(raw_payload, dict), "Checkpoint payload must be a mapping")
    need(
        raw_payload.get("data_version") == plan["data_version"]
        and raw_payload.get("label_revision_sha256") == plan["label_revision_sha256"]
        and raw_payload.get("execution_schema") == EXECUTION_SCHEMA
        and raw_payload.get("spatial_policy_sha256") == aug224.POLICY_SHA
        and raw_payload.get("preprocessing_mode") == CANONICAL_MODE
        and raw_payload.get("input_resolution_hw") == [224, 224]
        and raw_payload.get("train_label_smoothing") == TRAIN_LABEL_SMOOTHING
        and raw_payload.get("val_label_smoothing") == VAL_LABEL_SMOOTHING
        and raw_payload.get("variant") == s25_model.VARIANT,
        "Checkpoint top-level Exp 5A-2A s25 identity mismatch",
    )


class Exp5A2Res224LS005Seed25TrainingLoop(s24_exp5a2.Exp5A2Res224LS005TrainingLoop):
    """Exact same audited TrainingLoop as s24 Exp 5A-2A, pinned to seed20261025."""

    def __init__(self, model, plan, fetch, checkpoint, run_id, *, publish=None):
        labels.require_revision_identity(plan)
        preproc_data.require_preproc_identity(plan, expected_mode=CANONICAL_MODE)
        need(
            plan.get("execution_schema") == EXECUTION_SCHEMA
            and plan.get("variant") == s25_model.VARIANT
            and plan.get("train_label_smoothing") == TRAIN_LABEL_SMOOTHING
            and plan.get("val_label_smoothing") == VAL_LABEL_SMOOTHING
            and plan.get("normalization_policy") == s25_model.NORM_POLICY
            and plan.get("temporal_sampling") == sampling.POLICY
            and plan.get("spatial_augmentation") == aug224.POLICY
            and plan.get("input_resolution_hw") == [224, 224],
            "Only Exp 5A-2A s25 plans accepted",
        )
        s25_model.validate_architecture(model)
        revision = labels.LabelRevision()

        def guarded_fetch(split, index):
            batch = fetch(split, index)
            labels.require_revision_identity(batch)
            preproc_data.require_preproc_identity(batch, expected_mode=CANONICAL_MODE)
            need(batch["label_revision_sha256"] == plan["label_revision_sha256"], "Batch/plan revision mismatch")
            need(batch.get("input_resolution_hw") == [224, 224], "Batch input_resolution_hw must be [224, 224]")
            vid = plan[split + "_ids"][index]
            ref = revision.record(vid, split)
            need(
                batch["targets"].tolist() == [ref["class_id"]]
                and batch["binary_targets"].tolist() == [ref["binary_label"]]
                and batch["records"][0]["video_id"] == vid
                and batch["records"][0]["original_class"] == ref["original_class"]
                and batch["records"][0]["effective_class"] == ref["effective_class"],
                "Effective 8-class target or provenance mismatch",
            )
            if split == "train":
                need(batch.get("spatial_policy_sha256") == aug224.POLICY_SHA, "Missing 224x224 train spatial policy SHA")
            else:
                need("spatial_policy_sha256" not in batch, "Validation must not carry spatial aug policy")
            return batch

        need(
            plan.get("test_enabled") is False
            and plan["seed"] == s25_model.SEED
            and plan["max_epochs"] == 30
            and plan["patience"] == 5
            and plan["effective"] == 16
            and plan["checkpoint_every"] == 25
            and len(plan["train_ids"]) == 7192
            and len(plan["validation_ids"]) == 1547,
            "Fixed formal seed20261025 8-class scope required",
        )
        self.device = next(model.parameters()).device
        need(
            self.device.type in ("cpu", "cuda")
            and all(p.dtype == torch.float32 and p.device == self.device for p in model.parameters()),
            "Need single FP32 device",
        )
        need(bool(run_id), "Missing run ID")
        self.run_id, self.publish = run_id, publish
        self.model, self.plan, self.fetch, self.checkpoint = (
            model,
            deepcopy(plan),
            guarded_fetch,
            Path(checkpoint),
        )
        s25_model.training_mode(model)
        self.optimizer = torch.optim.Adam(
            [p for p in model.parameters() if p.requires_grad],
            lr=1e-4,
            betas=(0.9, 0.999),
            eps=1e-8,
            weight_decay=0.0,
            amsgrad=False,
            foreach=False,
            fused=False,
        )
        self.state = {
            "epoch": 0,
            "cursor": 0,
            "updates": 0,
            "train_metrics": loop_core.metrics_state(loop_core.EightClassMetrics()),
            "history": [],
            "best_epoch": None,
            "best_ce": None,
            "bad_epochs": 0,
        }
        self.best_model, self.valid, self.started = None, True, False
        self.committed = deepcopy(self.state)

    def _payload(self, state=None, best=None):
        payload = runtime.TrainingLoop._payload(self, state, best)
        payload["execution_schema"] = EXECUTION_SCHEMA
        payload["variant"] = s25_model.VARIANT
        payload["input_resolution_hw"] = [224, 224]
        payload["train_label_smoothing"] = TRAIN_LABEL_SMOOTHING
        payload["val_label_smoothing"] = VAL_LABEL_SMOOTHING
        payload["data_version"] = self.plan["data_version"]
        payload["label_revision_sha256"] = self.plan["label_revision_sha256"]
        payload["spatial_policy_sha256"] = self.plan["spatial_policy_sha256"]
        payload["normalization_policy"] = self.plan["normalization_policy"]
        payload["preprocessing_version"] = self.plan["preprocessing_version"]
        payload["preprocessing_policy_sha256"] = self.plan["preprocessing_policy_sha256"]
        payload["preprocessing_mode"] = self.plan["preprocessing_mode"]
        return payload

    def resume(self):
        labels.require_revision_identity(self.plan)
        preproc_data.require_preproc_identity(self.plan, expected_mode=CANONICAL_MODE)
        need(self.plan.get("execution_schema") == EXECUTION_SCHEMA, "Wrong execution_schema on resume")
        raw = torch.load(self.checkpoint, map_location="cpu", weights_only=True)
        verify_checkpoint_identity(raw, self.plan)
        return runtime.TrainingLoop.resume(self)


def _base_plan():
    s25_parent_disk = original.read(PARENT_S25_P31_RUN / "plan.json")
    s25_parent_sha = original.core.plan_digest(s25_parent_disk)
    need(s25_parent_sha == PARENT_S25_P31_PLAN_SHA, "Parent s25 3.1 baseline plan SHA mismatch")
    original.completed_result(PARENT_S25_P31_RUN, s25_parent_disk)

    s24_5a2_disk = original.read(S24_EXP5A2_RUN / "plan.json")
    s24_5a2_sha = original.core.plan_digest(s24_5a2_disk)
    need(s24_5a2_sha == S24_EXP5A2_PLAN_SHA, "Completed s24 Exp 5A-2A plan SHA mismatch")
    original.completed_result(S24_EXP5A2_RUN, s24_5a2_disk)

    cur_runtime = {**baseline_formal.runtime_identity(), "torchvision": torchvision.__version__}
    need(cur_runtime == s24_5a2_disk["runtime"], "Runtime drifted vs s24 Exp 5A-2A")

    plan = deepcopy(s24_5a2_disk)
    plan.pop("exp5a2_verify_acceptance", None)
    plan["seed"] = s25_model.SEED
    plan["initialization"] = {
        **deepcopy(s24_5a2_disk["initialization"]),
        "head": "Linear(768, 8)_isolated_head_seed_20264025_zero_bias",
    }
    plan["preregistered_promotion"] = _build_preregistered_confirmation_s25()
    plan.update(
        execution_schema=EXECUTION_SCHEMA,
        purpose="exp5a2_seed20261025_paired_confirmation_224x224_section31_ls005_vs_s25_3_1_baseline",
        model_display_name="Swin3D-T 八類＋3.1（Exp 5A-2A s25 成對確認：整幀 224×224＋LS ε=0.05）",
        parent_s25_3_1_baseline_run=str(PARENT_S25_P31_RUN),
        parent_s25_3_1_baseline_plan_sha256=s25_parent_sha,
        s24_exp5a2_predecessor_run=str(S24_EXP5A2_RUN),
        s24_exp5a2_predecessor_plan_sha256=s24_5a2_sha,
        train_label_smoothing=TRAIN_LABEL_SMOOTHING,
        val_label_smoothing=VAL_LABEL_SMOOTHING,
        allowed_run_directory=str(RUN),
        gpu_policy=gpu_policy_mod.make_gpu_policy(),
        automatic_next_arm=False,
        automatic_restart=False,
        test_records_included=False,
    )
    hashes = deepcopy(s24_5a2_disk["code_sha256"])
    for p in sorted((ROOT / "development/swin3d_t_eight_class_exp5a2_224_ls005_s25_v1").glob("*.py")):
        hashes[str(p.relative_to(ROOT))] = original.sha(p)
    plan["code_sha256"] = dict(sorted(hashes.items()))
    labels.require_revision_identity(plan)
    preproc_data.require_preproc_identity(plan, expected_mode=CANONICAL_MODE)
    return plan


def build_plan(*, require_verify=True):
    plan = _base_plan()
    if require_verify:
        rep = original.read(VERIFY_REPORT)
        need(
            rep.get("status") == "PASS_EXP5A2_S25_VERIFY"
            and rep.get("seed") == s25_model.SEED
            and rep.get("variant") == s25_model.VARIANT
            and rep.get("train_label_smoothing") == TRAIN_LABEL_SMOOTHING
            and rep.get("val_label_smoothing") == VAL_LABEL_SMOOTHING
            and rep.get("head_weight_matches_s25_3_1_baseline") is True
            and rep.get("head_weight_differs_from_s24") is True
            and rep.get("cpu_rng_parity_vs_s25_baseline_passed") is True
            and rep.get("cuda_rng_parity_vs_s25_baseline_passed") is True
            and rep.get("all_12_blocks_full_8x7x7_no_clipping") is True
            and rep.get("gpu_deterministic_ls_step_passed") is True
            and rep.get("test_rejection_passed") is True
            and rep.get("test_video_opens") == 0,
            "Missing or mismatched Exp 5A-2A s25 verify report",
        )
        plan["exp5a2_s25_verify_acceptance"] = {
            "path": str(VERIFY_REPORT),
            "sha256": original.sha(VERIFY_REPORT),
        }
    return plan


def verify_plan(plan, expected_hash):
    labels.require_revision_identity(plan)
    preproc_data.require_preproc_identity(plan, expected_mode=CANONICAL_MODE)
    need(
        plan.get("execution_schema") == EXECUTION_SCHEMA
        and original.core.plan_digest(plan) == expected_hash,
        "Exp 5A-2A s25 plan identity mismatch",
    )
    need(plan == build_plan(require_verify=True), "Code, runtime, or plan changed")


def new_run_path(variant):
    need(variant == s25_model.VARIANT, f"Unexpected variant: {variant}")
    return RUN


def _predecessor(plan):
    labels.require_revision_identity(plan)
    preproc_data.require_preproc_identity(plan, expected_mode=CANONICAL_MODE)
    s25_base = original.read(PARENT_S25_P31_RUN / "plan.json")
    need(
        original.core.plan_digest(s25_base) == plan["parent_s25_3_1_baseline_plan_sha256"],
        "Parent s25 3.1 plan mismatch",
    )
    original.completed_result(PARENT_S25_P31_RUN, s25_base)


def install_s25_training_mode():
    loop_core.training_mode = s25_model.training_mode
    base_runtime.core.training_mode = s25_model.training_mode
    runtime.training_mode = s25_model.training_mode
    aca_engine.training_mode = s25_model.training_mode


def execute(plan_path, expected_hash, *, resume=False):
    install_s25_training_mode()
    original.verify_plan = verify_plan
    original.run_path = new_run_path
    original.require_predecessor = _predecessor
    original.assert_idle_gpu = gpu_policy_mod.assert_idle_gpu
    original.initialized = s25_model.initialized
    original.rt = SimpleNamespace(
        **{
            **vars(runtime),
            "VerifiedDataset": s25_data.SwinEightClassPreproc31Res224Seed25Dataset,
            "EpochStream": s25_data.SwinEightClassPreproc31Res224Seed25EpochStream,
            "TrainingLoop": Exp5A2Res224LS005Seed25TrainingLoop,
        }
    )
    return original.execute(plan_path, expected_hash, RUN, resume=resume)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    prepare = sub.add_parser("prepare")
    prepare.add_argument("--output", type=Path, required=True)
    for command in ("start", "resume"):
        p = sub.add_parser(command)
        p.add_argument("--plan", type=Path, required=True)
        p.add_argument("--plan-sha256", required=True)
    args = parser.parse_args()
    if args.command == "prepare":
        plan = build_plan(require_verify=True)
        observed = gpu_policy_mod.assert_idle_gpu(plan["gpu_policy"])
        path = original.safe_new_directory(args.output)
        runtime.atomic_json(path / "plan.json", plan)
        runtime.atomic_json(
            path / "review.json",
            {
                "status": "prepared_not_started",
                "at_taiwan": runtime.now(),
                "plan_sha256": original.core.plan_digest(plan),
                "seed": s25_model.SEED,
                "variant": s25_model.VARIANT,
                "input_resolution_hw": [224, 224],
                "train_label_smoothing": TRAIN_LABEL_SMOOTHING,
                "val_label_smoothing": VAL_LABEL_SMOOTHING,
                "gpu_processes": observed,
                "run_directory": str(RUN),
                "model_instances": 0,
                "video_decodes": 0,
                "optimizer_updates": 0,
                "test_video_opens": 0,
                "automatic_restart": False,
            },
        )
        print(original.core.plan_digest(plan), flush=True)
    else:
        execute(args.plan, args.plan_sha256, resume=(args.command == "resume"))


if __name__ == "__main__":
    main()
