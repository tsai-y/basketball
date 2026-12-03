"""Paired seed20261025 launcher for Swin3D-T 8-class single-head: `--arm raw` vs `--arm preproc31`."""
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
from development.aca_preproc_v1 import preproc
from development.aca_reconstruction_v2 import engine as aca_engine
from development.aca_reconstruction_v2 import formal_train as original
from development.aca_reconstruction_v2 import training_runtime as runtime
from development.aca_spatial_pair_v1 import formal_train as gpu_policy_mod
from development.aca_spatial_v1 import augment
from development.aca_temporal_v1 import sampling
from development.adjudicated_input_v1 import adapter as labels
from development.swin3d_t_eight_class_preproc31_v1 import formal_train as s24_p31
from development.swin3d_t_eight_class_v1 import formal_train as s24_raw
from . import data as pair_data
from . import model as pair_model

ROOT = labels.f.ROOT
CURRENT = labels.CURRENT
CPU_VERIFY_REPORT = CURRENT / "swin3d_t_eight_class_pair25_verify_20261203_v1/cpu_verify_report.json"
S24_RAW_PLAN_SHA = "12f21a679ded2923b91935ce3dfaefe61b54bb5611d35edba62568802ae9128e"
S24_P31_PLAN_SHA = "679e0a16148674634ec634b150d0d7ee416a4bf3959385920b72a40dbec726c0"
need = original.need

ARM_CONFIG = {
    "raw": {
        "mode": "bypass",
        "execution_schema": "swin3d_t_eight_class_raw_seed25_formal_v1",
        "run_dir": CURRENT / "swin3d_t_eight_class_spatial_seed20261025_labelrev1_v1",
        "display_name": "含動態位置索引修正的 Swin3D-T（八類單頭原片基準, seed20261025）",
        "purpose": "paired_seed20261025_confirmation_raw_baseline_for_exp7_on_swin3d_t_eight_class",
        "preprocessing_order": "bypass_raw_then_resize120x160_then_train_spatial_aug",
    },
    "preproc31": {
        "mode": "median_clahe",
        "execution_schema": "swin3d_t_eight_class_preproc31_seed25_formal_v1",
        "run_dir": CURRENT / "swin3d_t_eight_class_preproc31_spatial_seed20261025_labelrev1_v1",
        "display_name": "含動態位置索引修正的 Swin3D-T（八類單頭＋Section 3.1 Median3＋CLAHE, seed20261025）",
        "purpose": "paired_seed20261025_confirmation_exp7_median3_lab_clahe_on_swin3d_t_eight_class",
        "preprocessing_order": "preproc_3_1_native320x240_then_resize120x160_then_train_spatial_aug",
    },
}


def verify_checkpoint_identity(raw_payload, plan, arm):
    cfg = ARM_CONFIG[arm]
    need(isinstance(raw_payload, dict), "Checkpoint payload must be a mapping")
    need(
        raw_payload.get("data_version") == plan["data_version"]
        and raw_payload.get("label_revision_sha256") == plan["label_revision_sha256"]
        and raw_payload.get("execution_schema") == cfg["execution_schema"]
        and raw_payload.get("seed") == pair_model.SEED
        and raw_payload.get("preprocessing_mode") == cfg["mode"],
        f"Checkpoint top-level seed25 ({arm}) identity mismatch",
    )


def make_training_loop_cls(arm):
    cfg = ARM_CONFIG[arm]
    mode = cfg["mode"]
    schema = cfg["execution_schema"]

    class _Seed25TrainingLoop(runtime.TrainingLoop):
        def __init__(self, model, plan, fetch, checkpoint, run_id, *, publish=None):
            labels.require_revision_identity(plan)
            need(
                plan.get("execution_schema") == schema
                and plan.get("variant") == pair_model.VARIANT
                and plan.get("seed") == pair_model.SEED
                and plan.get("preprocessing_mode") == mode
                and plan.get("normalization_policy") == pair_model.NORM_POLICY
                and plan.get("temporal_sampling") == sampling.POLICY
                and plan.get("spatial_augmentation") == augment.POLICY,
                f"Only seed25 ({arm}) Swin3D-T 8-class plan accepted",
            )
            pair_model.validate_architecture(model)
            revision = labels.LabelRevision()

            def guarded_fetch(split, index):
                batch = fetch(split, index)
                labels.require_revision_identity(batch)
                need(batch["label_revision_sha256"] == plan["label_revision_sha256"], "Batch/plan revision mismatch")
                need(batch["preprocessing_mode"] == mode, "Batch preprocessing_mode mismatch")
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
                    need(batch.get("spatial_policy_sha256") == augment.POLICY_SHA, "Missing spatial policy SHA")
                    need(batch.get("spatial_seed") == pair_model.SEED, "Wrong spatial seed")
                else:
                    need("spatial_policy_sha256" not in batch, "Validation must not carry spatial aug policy")
                return batch

            need(
                plan.get("test_enabled") is False
                and plan["max_epochs"] == 30
                and plan["patience"] == 5
                and plan["effective"] == 16
                and plan["checkpoint_every"] == 25
                and len(plan["train_ids"]) == 7192
                and len(plan["validation_ids"]) == 1547,
                "Fixed formal 8-class scope required",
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
            pair_model.training_mode(model)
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
            payload["execution_schema"] = schema
            payload["seed"] = self.plan["seed"]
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
            need(self.plan.get("execution_schema") == schema, "Wrong execution_schema on resume")
            raw = torch.load(self.checkpoint, map_location="cpu", weights_only=True)
            verify_checkpoint_identity(raw, self.plan, arm)
            return super().resume()

    return _Seed25TrainingLoop


def _base_plan(arm: str):
    need(arm in ARM_CONFIG, f"Unknown arm: {arm}")
    cfg = ARM_CONFIG[arm]

    s24_raw_plan = original.read(s24_raw.RUN / "plan.json")
    s24_p31_plan = original.read(s24_p31.RUN / "plan.json")
    need(original.core.plan_digest(s24_raw_plan) == S24_RAW_PLAN_SHA, "seed24 raw plan changed")
    need(original.core.plan_digest(s24_p31_plan) == S24_P31_PLAN_SHA, "seed24 preproc31 plan changed")
    original.completed_result(s24_raw.RUN, s24_raw_plan)
    original.completed_result(s24_p31.RUN, s24_p31_plan)

    cur_runtime = {**baseline_formal.runtime_identity(), "torchvision": torchvision.__version__}
    need(cur_runtime == s24_raw_plan["runtime"], "Runtime drifted vs seed24 baseline")

    plan = deepcopy(s24_p31_plan)
    plan.update(
        execution_schema=cfg["execution_schema"],
        arm=arm,
        seed=pair_model.SEED,
        purpose=cfg["purpose"],
        model_display_name=cfg["display_name"],
        paired_seed24_raw_run=str(s24_raw.RUN),
        paired_seed24_raw_plan_sha256=S24_RAW_PLAN_SHA,
        paired_seed24_preproc31_run=str(s24_p31.RUN),
        paired_seed24_preproc31_plan_sha256=S24_P31_PLAN_SHA,
        preprocessing=deepcopy(preproc.POLICY),
        preprocessing_version=preproc.VERSION,
        preprocessing_policy_sha256=preproc.POLICY_SHA,
        preprocessing_mode=cfg["mode"],
        preprocessing_order=cfg["preprocessing_order"],
        initialization={
            "backbone": "torchvision_Swin3D_T_KINETICS400_V1_locked_local_sha256",
            "weight_sha256": pair_model.WEIGHT_SHA,
            "head": "Linear(768, 8)_isolated_head_seed_20264025_zero_bias",
            "expected_total_params": pair_model.EXPECTED_TOTAL_PARAMS,
        },
        allowed_run_directory=str(cfg["run_dir"]),
        gpu_policy=gpu_policy_mod.make_gpu_policy(),
        automatic_next_arm=False,
        automatic_restart=False,
        test_records_included=False,
    )
    hashes = deepcopy(s24_p31_plan["code_sha256"])
    for p in sorted((ROOT / "development/swin3d_t_eight_class_pair25_v1").glob("*.py")):
        hashes[str(p.relative_to(ROOT))] = original.sha(p)
    plan["code_sha256"] = dict(sorted(hashes.items()))
    labels.require_revision_identity(plan)
    return plan


def build_plan(arm: str, *, require_cpu_verify=True):
    plan = _base_plan(arm)
    if require_cpu_verify:
        rep = original.read(CPU_VERIFY_REPORT)
        need(
            rep.get("status") == "PASS_CPU_VERIFY"
            and rep.get("seed") == pair_model.SEED
            and rep.get("head_seed") == pair_model.HEAD_SEED
            and rep.get("non_head_tensors_verified") == 183
            and rep.get("bypass_val_tensor_match") == "2/2"
            and rep.get("preproc31_differs_from_bypass") is True
            and rep.get("test_rejection_passed") is True
            and rep.get("test_video_opens") == 0,
            "Missing or mismatched seed25 CPU verify report",
        )
        plan["cpu_verify_acceptance"] = {
            "path": str(CPU_VERIFY_REPORT),
            "sha256": original.sha(CPU_VERIFY_REPORT),
        }
    return plan


def install_swin_training_mode():
    loop_core.training_mode = pair_model.training_mode
    base_runtime.core.training_mode = pair_model.training_mode
    runtime.training_mode = pair_model.training_mode
    aca_engine.training_mode = pair_model.training_mode


def execute(arm: str, plan_path: Path, expected_hash: str, *, resume=False):
    cfg = ARM_CONFIG[arm]
    run_dir = cfg["run_dir"]
    mode = cfg["mode"]

    def _verify_plan(plan, digest):
        labels.require_revision_identity(plan)
        need(
            plan.get("execution_schema") == cfg["execution_schema"]
            and plan.get("arm") == arm
            and original.core.plan_digest(plan) == digest,
            f"Seed25 ({arm}) plan identity mismatch",
        )
        need(plan == build_plan(arm, require_cpu_verify=True), "Code, runtime, or plan changed")

    def _run_path(variant):
        need(variant == pair_model.VARIANT, f"Unexpected variant: {variant}")
        return run_dir

    def _predecessor(plan):
        labels.require_revision_identity(plan)
        p_raw = original.read(s24_raw.RUN / "plan.json")
        p_p31 = original.read(s24_p31.RUN / "plan.json")
        need(original.core.plan_digest(p_raw) == plan["paired_seed24_raw_plan_sha256"], "s24 raw plan mismatch")
        need(original.core.plan_digest(p_p31) == plan["paired_seed24_preproc31_plan_sha256"], "s24 p31 plan mismatch")
        original.completed_result(s24_raw.RUN, p_raw)
        original.completed_result(s24_p31.RUN, p_p31)

    install_swin_training_mode()
    original.verify_plan = _verify_plan
    original.run_path = _run_path
    original.require_predecessor = _predecessor
    original.assert_idle_gpu = gpu_policy_mod.assert_idle_gpu
    original.initialized = pair_model.initialized
    original.rt = SimpleNamespace(
        **{
            **vars(runtime),
            "VerifiedDataset": pair_data.DATASET_BY_MODE[mode],
            "EpochStream": pair_data.STREAM_BY_MODE[mode],
            "TrainingLoop": make_training_loop_cls(arm),
        }
    )
    return original.execute(plan_path, expected_hash, run_dir, resume=resume)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    prepare = sub.add_parser("prepare")
    prepare.add_argument("--arm", choices=sorted(ARM_CONFIG), required=True)
    prepare.add_argument("--output", type=Path, required=True)
    for command in ("start", "resume"):
        p = sub.add_parser(command)
        p.add_argument("--arm", choices=sorted(ARM_CONFIG), required=True)
        p.add_argument("--plan", type=Path, required=True)
        p.add_argument("--plan-sha256", required=True)
    args = parser.parse_args()
    if args.command == "prepare":
        plan = build_plan(args.arm, require_cpu_verify=True)
        observed = gpu_policy_mod.assert_idle_gpu(plan["gpu_policy"])
        path = original.safe_new_directory(args.output)
        runtime.atomic_json(path / "plan.json", plan)
        runtime.atomic_json(
            path / "review.json",
            {
                "status": "prepared_not_started",
                "at_taiwan": runtime.now(),
                "arm": args.arm,
                "seed": pair_model.SEED,
                "plan_sha256": original.core.plan_digest(plan),
                "preprocessing_mode": plan["preprocessing_mode"],
                "gpu_processes": observed,
                "run_directory": str(ARM_CONFIG[args.arm]["run_dir"]),
                "model_instances": 0,
                "video_decodes": 0,
                "optimizer_updates": 0,
                "test_video_opens": 0,
                "automatic_restart": False,
            },
        )
        print(original.core.plan_digest(plan), flush=True)
    else:
        execute(args.arm, args.plan, args.plan_sha256, resume=(args.command == "resume"))


if __name__ == "__main__":
    main()
