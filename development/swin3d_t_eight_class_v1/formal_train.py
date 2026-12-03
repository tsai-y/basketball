"""Formal Priority-1 launcher: Swin3D-T 8-class single-head baseline (Game-Grouped 70:15:15, labelrev1).

Full-system comparison against historical ACA 8-class labelrev1 baseline
(`aca_reconstruction_v2_aca_seed20261024_labelrev1_v1`) and authoritative baseline for
all subsequent 8-class single-factor studies (Exp 9 4x2 head, Exp 7 Section 3.1 on Swin,
Exp 3 layered LR / label smoothing, Exp 4 Stage-4 LSTA+TSCI).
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
from development.aca_reconstruction_v2 import engine as aca_engine
from development.aca_reconstruction_v2 import formal_train as original
from development.aca_reconstruction_v2 import training_runtime as runtime
from development.aca_spatial_pair_v1 import formal_train as gpu_policy_mod
from development.aca_spatial_v1 import augment
from development.aca_temporal_v1 import sampling
from development.adjudicated_input_v1 import adapter as labels
from . import data as swin_data
from . import model as swin_model

ROOT = labels.f.ROOT
CURRENT = labels.CURRENT
RUN = CURRENT / "swin3d_t_eight_class_spatial_seed20261024_labelrev1_v1"
HISTORICAL_ACA8_RUN = CURRENT / "aca_reconstruction_v2_aca_seed20261024_labelrev1_v1"
HISTORICAL_ACA8_PLAN = CURRENT / "aca_labelrev1_launch_plan_20261121_v1/plan.json"
HISTORICAL_ACA8_PLAN_SHA = "9c405ffba9496844b2b4a86dea36f972192a5280b7c6288987cce593a07d373d"
CPU_VERIFY_REPORT = CURRENT / "swin3d_t_eight_class_verify_20261202_v1/cpu_verify_report.json"
EXECUTION_SCHEMA = "swin3d_t_eight_class_single_head_formal_v1"
need = original.need

PREREGISTERED_PROTOCOL = {
    "task": "basketball51_eight_class",
    "split": "game_grouped_70_15_15_labelrev1_train7192_val1547_zero_test",
    "epoch_selection_metric": "lowest_full_eight_class_validation_ce",
    "promotion_criteria_for_followup_candidates": {
        "primary_gate": "lower_or_comparable_val_ce_without_regression_on_macro_f1_or_mp_recall",
        "tracked_metrics": ["val_ce", "eight_class_accuracy", "eight_class_macro_f1", "mp0_recall", "mp1_recall", "derived_binary_accuracy", "derived_binary_roc_auc", "derived_binary_brier", "derived_binary_ece_10bin"],
        "mandatory_diagnostics": ["per_game_8games_metrics", "mp0_mp1_shot_type_vs_make_miss_decomposition", "per_clip_logits_jsonl"],
        "second_seed_policy": "confirm_best_candidate_vs_direct_baseline_on_seed20261025",
    },
}


def verify_checkpoint_identity(raw_payload, plan):
    need(isinstance(raw_payload, dict), "Checkpoint payload must be a mapping")
    need(
        raw_payload.get("data_version") == plan["data_version"]
        and raw_payload.get("label_revision_sha256") == plan["label_revision_sha256"]
        and raw_payload.get("execution_schema") == EXECUTION_SCHEMA
        and raw_payload.get("spatial_policy_sha256") == augment.POLICY_SHA,
        "Checkpoint top-level Swin3D-T 8-class identity mismatch",
    )


class SwinEightClassTrainingLoop(runtime.TrainingLoop):
    """Historical 8-class TrainingLoop wrapped with Swin3D-T native norm and strict guards."""

    def __init__(self, model, plan, fetch, checkpoint, run_id, *, publish=None):
        labels.require_revision_identity(plan)
        need(
            plan.get("execution_schema") == EXECUTION_SCHEMA
            and plan.get("variant") == swin_model.VARIANT
            and plan.get("normalization_policy") == swin_model.NORM_POLICY
            and plan.get("temporal_sampling") == sampling.POLICY
            and plan.get("spatial_augmentation") == augment.POLICY,
            "Only Swin3D-T 8-class single-head plans accepted",
        )
        swin_model.validate_architecture(model)
        revision = labels.LabelRevision()

        def guarded_fetch(split, index):
            batch = fetch(split, index)
            labels.require_revision_identity(batch)
            need(batch["label_revision_sha256"] == plan["label_revision_sha256"], "Batch/plan revision mismatch")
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
                need(batch.get("spatial_policy_sha256") == augment.POLICY_SHA, "Missing train spatial policy SHA")
            else:
                need("spatial_policy_sha256" not in batch, "Validation must not carry spatial aug policy")
            return batch

        need(
            plan.get("test_enabled") is False
            and plan["seed"] == swin_model.SEED
            and plan["max_epochs"] == 30
            and plan["patience"] == 5
            and plan["effective"] == 16
            and plan["checkpoint_every"] == 25
            and len(plan["train_ids"]) == 7192
            and len(plan["validation_ids"]) == 1547,
            "Fixed formal single-seed 8-class scope required",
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
        swin_model.training_mode(model)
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
        payload = super()._payload(state, best)
        payload["execution_schema"] = EXECUTION_SCHEMA
        payload["data_version"] = self.plan["data_version"]
        payload["label_revision_sha256"] = self.plan["label_revision_sha256"]
        payload["spatial_policy_sha256"] = self.plan["spatial_policy_sha256"]
        payload["normalization_policy"] = self.plan["normalization_policy"]
        return payload

    def resume(self):
        labels.require_revision_identity(self.plan)
        need(self.plan.get("execution_schema") == EXECUTION_SCHEMA, "Wrong execution_schema on resume")
        raw = torch.load(self.checkpoint, map_location="cpu", weights_only=True)
        verify_checkpoint_identity(raw, self.plan)
        return super().resume()


def _base_plan():
    control_disk = original.read(HISTORICAL_ACA8_PLAN)
    control_sha = original.core.plan_digest(control_disk)
    need(control_sha == HISTORICAL_ACA8_PLAN_SHA, "Pinned historical ACA 8-class plan SHA mismatch")
    need(
        swin_model.WEIGHTS.is_file()
        and not swin_model.WEIGHTS.is_symlink()
        and swin_model.sha(swin_model.WEIGHTS) == swin_model.WEIGHT_SHA,
        "Locked Kinetics-400 weight mismatch",
    )

    cur_runtime = {**baseline_formal.runtime_identity(), "torchvision": torchvision.__version__}
    old_runtime = control_disk["runtime"]
    runtime_diffs = {
        k: {"historical": old_runtime.get(k), "current": cur_runtime.get(k)}
        for k in sorted(set(cur_runtime) | set(old_runtime))
        if cur_runtime.get(k) != old_runtime.get(k)
    }
    need(
        set(runtime_diffs) <= {"opencv"},
        f"Unexpected non-OpenCV runtime change vs historical control: {runtime_diffs}",
    )

    plan = deepcopy(control_disk)
    plan.update(
        execution_schema=EXECUTION_SCHEMA,
        variant=swin_model.VARIANT,
        purpose="priority1_swin3d_t_eight_class_single_head_baseline_game_grouped_labelrev1",
        model_display_name="含動態位置索引修正的 Swin3D-T（八類單頭基準＋Temporal50＋Spatial）",
        historical_aca8_control_run=str(HISTORICAL_ACA8_RUN),
        historical_aca8_control_plan_sha256=control_sha,
        runtime=cur_runtime,
        runtime_delta_vs_control={
            **runtime_diffs,
            "validation_bit_exact_tensor_sha256_enforced_per_sample": True,
        },
        temporal_sampling=sampling.POLICY,
        spatial_augmentation=augment.POLICY,
        spatial_policy_sha256=augment.POLICY_SHA,
        input_contract_sha256=None,
        pixel_contract_parent_sha256=labels.f.CONTRACT_SHA256,
        normalization_policy=swin_model.NORM_POLICY,
        initialization={
            "backbone": "torchvision_Swin3D_T_KINETICS400_V1_locked_local_sha256",
            "weight_sha256": swin_model.WEIGHT_SHA,
            "head": "Linear(768, 8)_isolated_head_seed_20264024_zero_bias",
            "expected_total_params": swin_model.EXPECTED_TOTAL_PARAMS,
        },
        preregistered_protocol=PREREGISTERED_PROTOCOL,
        allowed_run_directory=str(RUN),
        gpu_policy=gpu_policy_mod.make_gpu_policy(),
        execution_order=[swin_model.VARIANT],
        automatic_next_arm=False,
        automatic_restart=False,
        test_records_included=False,
    )
    hashes = deepcopy(control_disk["code_sha256"])
    for folder in (
        "swin3d_t_binary50_v1",
        "swin3d_t_eight_class_v1",
        "aca_temporal_v1",
        "aca_spatial_v1",
    ):
        for p in sorted((ROOT / "development" / folder).glob("*.py")):
            hashes[str(p.relative_to(ROOT))] = original.sha(p)
    hashes["development/aca_spatial_pair_v1/formal_train.py"] = original.sha(
        ROOT / "development/aca_spatial_pair_v1/formal_train.py"
    )
    plan["code_sha256"] = dict(sorted(hashes.items()))
    labels.require_revision_identity(plan)
    return plan


def build_plan(*, require_cpu_verify=True):
    plan = _base_plan()
    if require_cpu_verify:
        rep = original.read(CPU_VERIFY_REPORT)
        need(
            rep.get("status") == "PASS_CPU_VERIFY"
            and rep.get("weight_sha256") == swin_model.WEIGHT_SHA
            and rep.get("non_head_tensors_verified") == 183
            and rep.get("synthetic_output_shape") == [1, 8]
            and rep.get("test_rejection_passed") is True
            and rep.get("test_video_opens") == 0
            and rep.get("val_tensor_sha_match") == "2/2",
            "Missing or mismatched Swin3D-T 8-class CPU verify report",
        )
        plan["cpu_verify_acceptance"] = {
            "path": str(CPU_VERIFY_REPORT),
            "sha256": original.sha(CPU_VERIFY_REPORT),
        }
    return plan


def verify_plan(plan, expected_hash):
    labels.require_revision_identity(plan)
    need(
        plan.get("execution_schema") == EXECUTION_SCHEMA
        and original.core.plan_digest(plan) == expected_hash,
        "Swin3D-T 8-class plan identity mismatch",
    )
    need(plan == build_plan(require_cpu_verify=True), "Code, runtime, or plan changed")


def new_run_path(variant):
    need(variant == swin_model.VARIANT, f"Unexpected variant: {variant}")
    return RUN


def _predecessor(plan):
    labels.require_revision_identity(plan)
    control_plan = original.read(HISTORICAL_ACA8_RUN / "plan.json")
    need(
        original.core.plan_digest(control_plan) == plan["historical_aca8_control_plan_sha256"],
        "Historical ACA 8-class control plan mismatch",
    )
    original.completed_result(HISTORICAL_ACA8_RUN, control_plan)


def install_swin_training_mode():
    loop_core.training_mode = swin_model.training_mode
    base_runtime.core.training_mode = swin_model.training_mode
    runtime.training_mode = swin_model.training_mode
    aca_engine.training_mode = swin_model.training_mode


def execute(plan_path, expected_hash, *, resume=False):
    install_swin_training_mode()
    original.verify_plan = verify_plan
    original.run_path = new_run_path
    original.require_predecessor = _predecessor
    original.assert_idle_gpu = gpu_policy_mod.assert_idle_gpu
    original.initialized = swin_model.initialized
    original.rt = SimpleNamespace(
        **{
            **vars(runtime),
            "VerifiedDataset": swin_data.SwinEightClassSpatialDataset,
            "EpochStream": swin_data.SwinEightClassEpochStream,
            "TrainingLoop": SwinEightClassTrainingLoop,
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
        plan = build_plan(require_cpu_verify=True)
        observed = gpu_policy_mod.assert_idle_gpu(plan["gpu_policy"])
        path = original.safe_new_directory(args.output)
        runtime.atomic_json(path / "plan.json", plan)
        runtime.atomic_json(
            path / "review.json",
            {
                "status": "prepared_not_started",
                "at_taiwan": runtime.now(),
                "plan_sha256": original.core.plan_digest(plan),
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
