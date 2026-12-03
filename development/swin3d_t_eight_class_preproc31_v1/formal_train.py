"""Isolated Exp 7 launcher: Swin3D-T 8-class single-head + Section 3.1 (Median3 + LAB L CLAHE).

Strict single-factor comparison against completed parent baseline
`swin3d_t_eight_class_spatial_seed20261024_labelrev1_v1` (plan SHA
`12f21a679ded2923b91935ce3dfaefe61b54bb5611d35edba62568802ae9128e`):
  - Only change: apply deterministic native-320x240 Median(3x3) + LAB L CLAHE(3x3, 0.8)
    before INTER_AREA 120x160 resize (and before train-only spatial aug) on both train & val.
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
from development.aca_preproc_v1 import preproc
from development.aca_reconstruction_v2 import engine as aca_engine
from development.aca_reconstruction_v2 import formal_train as original
from development.aca_reconstruction_v2 import training_runtime as runtime
from development.aca_spatial_pair_v1 import formal_train as gpu_policy_mod
from development.aca_spatial_v1 import augment
from development.aca_temporal_v1 import sampling
from development.adjudicated_input_v1 import adapter as labels
from development.swin3d_t_eight_class_v1 import formal_train as parent_swin8
from development.swin3d_t_eight_class_v1 import model as swin_model
from . import data as p31_data

ROOT = labels.f.ROOT
CURRENT = labels.CURRENT
RUN = CURRENT / "swin3d_t_eight_class_preproc31_spatial_seed20261024_labelrev1_v1"
PARENT_SWIN8_RUN = parent_swin8.RUN
PARENT_SWIN8_PLAN_SHA = "12f21a679ded2923b91935ce3dfaefe61b54bb5611d35edba62568802ae9128e"
CPU_VERIFY_REPORT = CURRENT / "swin3d_t_eight_class_preproc31_verify_20261203_v1/cpu_verify_report.json"
EXECUTION_SCHEMA = "swin3d_t_eight_class_preproc31_single_head_formal_v1"
CANONICAL_MODE = p31_data.CANONICAL_MODE
need = original.need


def verify_checkpoint_identity(raw_payload, plan):
    need(isinstance(raw_payload, dict), "Checkpoint payload must be a mapping")
    need(
        raw_payload.get("data_version") == plan["data_version"]
        and raw_payload.get("label_revision_sha256") == plan["label_revision_sha256"]
        and raw_payload.get("execution_schema") == EXECUTION_SCHEMA
        and raw_payload.get("spatial_policy_sha256") == augment.POLICY_SHA
        and raw_payload.get("preprocessing_version") == plan["preprocessing_version"]
        and raw_payload.get("preprocessing_policy_sha256") == plan["preprocessing_policy_sha256"]
        and raw_payload.get("preprocessing_mode") == CANONICAL_MODE,
        "Checkpoint top-level Swin3D-T 8-class Preproc31 identity mismatch",
    )


class SwinEightClassPreproc31TrainingLoop(runtime.TrainingLoop):
    """Historical 8-class TrainingLoop wrapped with Swin3D-T native norm + Section 3.1 guards."""

    def __init__(self, model, plan, fetch, checkpoint, run_id, *, publish=None):
        labels.require_revision_identity(plan)
        preproc_data.require_preproc_identity(plan, expected_mode=CANONICAL_MODE)
        need(
            plan.get("execution_schema") == EXECUTION_SCHEMA
            and plan.get("variant") == swin_model.VARIANT
            and plan.get("normalization_policy") == swin_model.NORM_POLICY
            and plan.get("temporal_sampling") == sampling.POLICY
            and plan.get("spatial_augmentation") == augment.POLICY,
            "Only Swin3D-T 8-class Preproc31 plans accepted",
        )
        swin_model.validate_architecture(model)
        revision = labels.LabelRevision()

        def guarded_fetch(split, index):
            batch = fetch(split, index)
            labels.require_revision_identity(batch)
            preproc_data.require_preproc_identity(batch, expected_mode=CANONICAL_MODE)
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
        return super().resume()


def _base_plan():
    parent_disk = original.read(PARENT_SWIN8_RUN / "plan.json")
    parent_sha = original.core.plan_digest(parent_disk)
    need(parent_sha == PARENT_SWIN8_PLAN_SHA, "Parent Swin3D-T 8-class plan SHA mismatch")
    original.completed_result(PARENT_SWIN8_RUN, parent_disk)

    cur_runtime = {**baseline_formal.runtime_identity(), "torchvision": torchvision.__version__}
    need(cur_runtime == parent_disk["runtime"], "Runtime drifted vs parent Swin3D-T 8-class baseline")

    plan = deepcopy(parent_disk)
    plan.update(
        execution_schema=EXECUTION_SCHEMA,
        purpose="exp7_single_factor_section_3_1_median3_lab_clahe_on_swin3d_t_eight_class",
        model_display_name="含動態位置索引修正的 Swin3D-T（八類單頭＋Section 3.1 Median3＋CLAHE）",
        parent_swin8_baseline_run=str(PARENT_SWIN8_RUN),
        parent_swin8_baseline_plan_sha256=parent_sha,
        preprocessing=deepcopy(preproc.POLICY),
        preprocessing_version=preproc.VERSION,
        preprocessing_policy_sha256=preproc.POLICY_SHA,
        preprocessing_mode=CANONICAL_MODE,
        preprocessing_order="preproc_3_1_native320x240_then_resize120x160_then_train_spatial_aug",
        input_contract_sha256=None,
        fixed_uniform_tensor_match_claimed=False,
        allowed_run_directory=str(RUN),
        gpu_policy=gpu_policy_mod.make_gpu_policy(),
        automatic_next_arm=False,
        automatic_restart=False,
        test_records_included=False,
    )
    hashes = deepcopy(parent_disk["code_sha256"])
    for folder in ("aca_preproc_v1", "swin3d_t_eight_class_preproc31_v1"):
        for p in sorted((ROOT / "development" / folder).glob("*.py")):
            hashes[str(p.relative_to(ROOT))] = original.sha(p)
    plan["code_sha256"] = dict(sorted(hashes.items()))
    labels.require_revision_identity(plan)
    preproc_data.require_preproc_identity(plan, expected_mode=CANONICAL_MODE)
    return plan


def build_plan(*, require_cpu_verify=True):
    plan = _base_plan()
    if require_cpu_verify:
        rep = original.read(CPU_VERIFY_REPORT)
        need(
            rep.get("status") == "PASS_CPU_VERIFY"
            and rep.get("preprocessing_policy_sha256") == preproc.POLICY_SHA
            and rep.get("bypass_val_tensor_match") == "2/2"
            and rep.get("preproc31_differs_from_bypass") is True
            and rep.get("test_rejection_passed") is True
            and rep.get("test_video_opens") == 0,
            "Missing or mismatched Exp 7 CPU verify report",
        )
        plan["cpu_verify_acceptance"] = {
            "path": str(CPU_VERIFY_REPORT),
            "sha256": original.sha(CPU_VERIFY_REPORT),
        }
    return plan


def verify_plan(plan, expected_hash):
    labels.require_revision_identity(plan)
    preproc_data.require_preproc_identity(plan, expected_mode=CANONICAL_MODE)
    need(
        plan.get("execution_schema") == EXECUTION_SCHEMA
        and original.core.plan_digest(plan) == expected_hash,
        "Exp 7 plan identity mismatch",
    )
    need(plan == build_plan(require_cpu_verify=True), "Code, runtime, or plan changed")


def new_run_path(variant):
    need(variant == swin_model.VARIANT, f"Unexpected variant: {variant}")
    return RUN


def _predecessor(plan):
    labels.require_revision_identity(plan)
    preproc_data.require_preproc_identity(plan, expected_mode=CANONICAL_MODE)
    parent_plan = original.read(PARENT_SWIN8_RUN / "plan.json")
    need(
        original.core.plan_digest(parent_plan) == plan["parent_swin8_baseline_plan_sha256"],
        "Parent Swin3D-T 8-class plan mismatch",
    )
    original.completed_result(PARENT_SWIN8_RUN, parent_plan)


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
            "VerifiedDataset": p31_data.SwinEightClassPreproc31Dataset,
            "EpochStream": p31_data.SwinEightClassPreproc31EpochStream,
            "TrainingLoop": SwinEightClassPreproc31TrainingLoop,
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
                "preprocessing_policy_sha256": preproc.POLICY_SHA,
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
