"""Isolated Exp 9 launcher: Conditional Factorized Dual-Head p(t|x)p(m|t,x) on promoted s24 3.1 baseline.

Strict single-factor head parameterization comparison against promoted parent baseline
`swin3d_t_eight_class_preproc31_spatial_seed20261024_labelrev1_v1` (plan SHA
`679e0a16148674634ec634b150d0d7ee416a4bf3959385920b72a40dbec726c0`):
  - Identical Swin3D-T Kinetics-400 backbone, Section 3.1 Median3+CLAHE, Temporal50+Spatial,
    Adam(lr=1e-4, wd=0), FP32, micro1/eff16/tail8, seed=20261024, patience=5, lowest full
    8-class validation CE selection, and bit-exact pre-step-1 CPU+CUDA RNG state.
  - Only change: Linear(768, 8) softmax -> ConditionalFactorizedHead(768 -> 4 type + 4 make|type)
    with identical 27,856,622 parameter budget and exact joint 8-class NLL = CE(type) + BCE(make|type).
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
from development.swin3d_t_eight_class_preproc31_v1 import data as p31_data
from development.swin3d_t_eight_class_preproc31_v1 import formal_train as parent_p31
from . import model as exp9_model

ROOT = labels.f.ROOT
CURRENT = labels.CURRENT
RUN = CURRENT / "swin3d_t_eight_class_preproc31_exp9_condhead_seed20261024_labelrev1_v1"
PARENT_P31_RUN = parent_p31.RUN
PARENT_P31_PLAN_SHA = "679e0a16148674634ec634b150d0d7ee416a4bf3959385920b72a40dbec726c0"
VERIFY_REPORT = CURRENT / "swin3d_t_eight_class_exp9_condhead_verify_20261203_v1/verify_report.json"
EXECUTION_SCHEMA = "swin3d_t_eight_class_exp9_condhead_formal_v1"
CANONICAL_MODE = p31_data.CANONICAL_MODE
need = original.need

EXP9_PREREGISTERED_PROMOTION = {
    "direct_baseline_run": str(PARENT_P31_RUN),
    "direct_baseline_metrics_s24": {
        "val_ce": 0.8030213375510755,
        "eight_class_accuracy": 0.7149321266968326,
        "eight_class_macro_f1": 0.6064011044314006,
        "four_type_ce": 0.4863,
        "mp_combined_zone_hits_of_214": 48,
        "mp_combined_zone_recall": 48 / 214,
    },
    "epoch_selection_metric": "lowest_full_eight_class_validation_ce",
    "advance_to_seed20261025_if_either": {
        "rule_1_clear_win": "val_ce < 0.8030213375510755 AND eight_class_macro_f1 > 0.6064011044314006",
        "rule_2_comparable_ce_structural_win": (
            "val_ce <= 0.8080 (within +0.0050 tolerance) "
            "AND eight_class_macro_f1 >= 0.6164 (>= +0.0100) "
            "AND mp_combined_zone_hits > 48"
        ),
    },
}


def verify_checkpoint_identity(raw_payload, plan):
    need(isinstance(raw_payload, dict), "Checkpoint payload must be a mapping")
    need(
        raw_payload.get("data_version") == plan["data_version"]
        and raw_payload.get("label_revision_sha256") == plan["label_revision_sha256"]
        and raw_payload.get("execution_schema") == EXECUTION_SCHEMA
        and raw_payload.get("spatial_policy_sha256") == augment.POLICY_SHA
        and raw_payload.get("preprocessing_mode") == CANONICAL_MODE
        and raw_payload.get("head_factorization") == "conditional_4type_x_make_given_type",
        "Checkpoint top-level Exp 9 identity mismatch",
    )


class Exp9CondHeadTrainingLoop(runtime.TrainingLoop):
    """Historical 8-class TrainingLoop wrapped with Exp 9 ConditionalFactorizedHead & Section 3.1 guards."""

    def __init__(self, model, plan, fetch, checkpoint, run_id, *, publish=None):
        labels.require_revision_identity(plan)
        preproc_data.require_preproc_identity(plan, expected_mode=CANONICAL_MODE)
        need(
            plan.get("execution_schema") == EXECUTION_SCHEMA
            and plan.get("variant") == exp9_model.VARIANT
            and plan.get("normalization_policy") == exp9_model.NORM_POLICY
            and plan.get("temporal_sampling") == sampling.POLICY
            and plan.get("spatial_augmentation") == augment.POLICY,
            "Only Exp 9 conditional-head plans accepted",
        )
        exp9_model.validate_architecture(model)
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
            and plan["seed"] == exp9_model.SEED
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
        exp9_model.training_mode(model)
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
        payload["head_factorization"] = "conditional_4type_x_make_given_type"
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
    parent_disk = original.read(PARENT_P31_RUN / "plan.json")
    parent_sha = original.core.plan_digest(parent_disk)
    need(parent_sha == PARENT_P31_PLAN_SHA, "Parent s24 3.1 baseline plan SHA mismatch")
    original.completed_result(PARENT_P31_RUN, parent_disk)

    cur_runtime = {**baseline_formal.runtime_identity(), "torchvision": torchvision.__version__}
    need(cur_runtime == parent_disk["runtime"], "Runtime drifted vs parent s24 3.1 baseline")

    plan = deepcopy(parent_disk)
    plan.update(
        execution_schema=EXECUTION_SCHEMA,
        variant=exp9_model.VARIANT,
        purpose="exp9_single_factor_conditional_dual_head_p_t_x_p_m_t_x_on_promoted_s24_3_1_baseline",
        model_display_name="Swin3D-T 八類＋3.1（Exp 9：條件分解雙頭 p(t|x)p(m|t,x)）",
        parent_s24_3_1_baseline_run=str(PARENT_P31_RUN),
        parent_s24_3_1_baseline_plan_sha256=parent_sha,
        head_factorization="conditional_4type_x_make_given_type",
        loss_identity="exact_joint_8class_NLL_equals_CE_4type_plus_BCE_make_given_true_type_coeff_1_1",
        initialization={
            "backbone": "torchvision_Swin3D_T_KINETICS400_V1_locked_local_sha256",
            "weight_sha256": exp9_model.WEIGHT_SHA,
            "head": "ConditionalFactorizedHead(768 -> Linear(768,4) type + Linear(768,4) make|type)_head_seed_20264024_zero_bias",
            "expected_total_params": exp9_model.EXPECTED_TOTAL_PARAMS,
            "pre_first_forward_cpu_and_cuda_rng_parity_verified": True,
        },
        preregistered_promotion=EXP9_PREREGISTERED_PROMOTION,
        allowed_run_directory=str(RUN),
        gpu_policy=gpu_policy_mod.make_gpu_policy(),
        execution_order=[exp9_model.VARIANT],
        automatic_next_arm=False,
        automatic_restart=False,
        test_records_included=False,
    )
    hashes = deepcopy(parent_disk["code_sha256"])
    for p in sorted((ROOT / "development/swin3d_t_eight_class_exp9_condhead_v1").glob("*.py")):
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
            rep.get("status") == "PASS_EXP9_VERIFY"
            and rep.get("non_head_tensors_verified") == 183
            and rep.get("total_params") == exp9_model.EXPECTED_TOTAL_PARAMS
            and rep.get("prob_sum_to_one_passed") is True
            and rep.get("joint_ce_equals_type_ce_plus_make_bce_passed") is True
            and rep.get("backward_gradient_parity_passed") is True
            and rep.get("cpu_rng_parity_vs_single_head_passed") is True
            and rep.get("cuda_rng_parity_vs_single_head_passed") is True
            and rep.get("test_rejection_passed") is True
            and rep.get("test_video_opens") == 0,
            "Missing or mismatched Exp 9 verify report",
        )
        plan["exp9_verify_acceptance"] = {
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
        "Exp 9 plan identity mismatch",
    )
    need(plan == build_plan(require_verify=True), "Code, runtime, or plan changed")


def new_run_path(variant):
    need(variant == exp9_model.VARIANT, f"Unexpected variant: {variant}")
    return RUN


def _predecessor(plan):
    labels.require_revision_identity(plan)
    preproc_data.require_preproc_identity(plan, expected_mode=CANONICAL_MODE)
    parent_plan = original.read(PARENT_P31_RUN / "plan.json")
    need(
        original.core.plan_digest(parent_plan) == plan["parent_s24_3_1_baseline_plan_sha256"],
        "Parent s24 3.1 baseline plan mismatch",
    )
    original.completed_result(PARENT_P31_RUN, parent_plan)


def install_exp9_training_mode():
    loop_core.training_mode = exp9_model.training_mode
    base_runtime.core.training_mode = exp9_model.training_mode
    runtime.training_mode = exp9_model.training_mode
    aca_engine.training_mode = exp9_model.training_mode


def execute(plan_path, expected_hash, *, resume=False):
    install_exp9_training_mode()
    original.verify_plan = verify_plan
    original.run_path = new_run_path
    original.require_predecessor = _predecessor
    original.assert_idle_gpu = gpu_policy_mod.assert_idle_gpu
    original.initialized = exp9_model.initialized
    original.rt = SimpleNamespace(
        **{
            **vars(runtime),
            "VerifiedDataset": p31_data.SwinEightClassPreproc31Dataset,
            "EpochStream": p31_data.SwinEightClassPreproc31EpochStream,
            "TrainingLoop": Exp9CondHeadTrainingLoop,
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
