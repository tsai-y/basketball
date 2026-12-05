"""Isolated Exp 5A launcher: Single-factor 224x224 (INTER_AREA) resolution on s24 3.1 single-head baseline.

Only change vs promoted champion `swin3d_t_eight_class_preproc31_spatial_seed20261024_labelrev1_v1`
(`plan_sha256 = 679e0a16148674634ec634b150d0d7ee416a4bf3959385920b72a40dbec726c0`):
  - After native-320x240 Section 3.1 (Median3 + LAB L CLAHE), directly resize with cv2.INTER_AREA
    to 224x224 instead of 120x160 (expanding Stage 4 spatial grid from 4x5 to full 7x7 and
    aligning all 12 Swin3D-T blocks to native Kinetics-400 (8, 7, 7) windows with zero clipping).
  - Pretrained Kinetics-400 backbone (183 tensors), 8-class single-head weights/bias,
    Section 3.1 policy, Temporal50 + identical SHA256 flip/color draws, Adam(lr=1e-4, wd=0),
    unsmoothed 8-class CE, FP32, micro1/eff16/tail8, seed=20261024, patience=5, and pre-step-1
    CPU+CUDA RNG states are 100% identical to the promoted champion.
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
from development.swin3d_t_eight_class_preproc31_v1 import formal_train as parent_p31
from . import data as exp5a_data
from . import model as exp5a_model

ROOT = labels.f.ROOT
CURRENT = labels.CURRENT
RUN = CURRENT / "swin3d_t_eight_class_preproc31_exp5a_224_seed20261024_labelrev1_v1"
PARENT_P31_RUN = parent_p31.RUN
PARENT_P31_PLAN_SHA = "679e0a16148674634ec634b150d0d7ee416a4bf3959385920b72a40dbec726c0"
VERIFY_REPORT = CURRENT / "swin3d_t_eight_class_exp5a_224_verify_20261205_v1/verify_report.json"
EXECUTION_SCHEMA = "swin3d_t_eight_class_exp5a_224_formal_v1"
CANONICAL_MODE = exp5a_data.CANONICAL_MODE
need = original.need


def _build_preregistered_promotion() -> dict:
    parent_summary = original.read(PARENT_P31_RUN / "summary.json")
    sv = parent_summary["selected_validation"]
    base_ce = float(sv["ce"])
    base_acc = float(sv["accuracy"])
    base_macro_f1 = float(sv["macro_f1"])
    return {
        "direct_baseline_run": str(PARENT_P31_RUN),
        "direct_baseline_summary_sha256": original.sha(PARENT_P31_RUN / "summary.json"),
        "direct_baseline_metrics_s24": {
            "val_ce": base_ce,
            "eight_class_accuracy": base_acc,
            "eight_class_macro_f1": base_macro_f1,
        },
        "epoch_selection_metric": "lowest_full_eight_class_validation_ce",
        "precedence": (
            "preregistered_promotion numeric thresholds (rule_1 or rule_2 on Val CE, Macro-F1, and 8-class Accuracy) "
            "exclusively govern advancement to seed20261025; mp0/mp1 zone and exact recall are mandatory "
            "diagnostic disclosures reporting any trade-offs and do not act as an additional hard gate."
        ),
        "thresholds": {
            "rule_1_val_ce_lt": base_ce,
            "rule_1_macro_f1_gt": base_macro_f1,
            "rule_2_val_ce_le": 0.8080,
            "rule_2_macro_f1_ge": 0.6164,
            "rule_2_accuracy_ge": base_acc,
        },
        "advance_to_seed20261025_if_either": {
            "rule_1_clear_win": f"val_ce < {base_ce!r} AND eight_class_macro_f1 > {base_macro_f1!r}",
            "rule_2_comparable_ce_macro_f1_win": (
                f"val_ce <= 0.8080 (within +0.0050 tolerance) "
                f"AND eight_class_macro_f1 >= 0.6164 (>= +0.0100) "
                f"AND eight_class_accuracy >= {base_acc!r}"
            ),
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
        and raw_payload.get("variant") == exp5a_model.VARIANT,
        "Checkpoint top-level Exp 5A identity mismatch",
    )


class Exp5ARes224TrainingLoop(runtime.TrainingLoop):
    """Audited 8-class TrainingLoop using 224x224-guarded Swin3D-T and standard unsmoothed 8-class CE."""

    def __init__(self, model, plan, fetch, checkpoint, run_id, *, publish=None):
        labels.require_revision_identity(plan)
        preproc_data.require_preproc_identity(plan, expected_mode=CANONICAL_MODE)
        need(
            plan.get("execution_schema") == EXECUTION_SCHEMA
            and plan.get("variant") == exp5a_model.VARIANT
            and plan.get("normalization_policy") == exp5a_model.NORM_POLICY
            and plan.get("temporal_sampling") == sampling.POLICY
            and plan.get("spatial_augmentation") == aug224.POLICY
            and plan.get("input_resolution_hw") == [224, 224],
            "Only Exp 5A 224x224 plans accepted",
        )
        exp5a_model.validate_architecture(model)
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
            and plan["seed"] == exp5a_model.SEED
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
        exp5a_model.training_mode(model)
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
        payload["variant"] = exp5a_model.VARIANT
        payload["input_resolution_hw"] = [224, 224]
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

    preregistered_promotion = _build_preregistered_promotion()
    plan = deepcopy(parent_disk)
    plan["execution_order"] = [exp5a_model.VARIANT]
    plan["initialization"] = {
        **deepcopy(parent_disk["initialization"]),
        "variant": exp5a_model.VARIANT,
        "input_shape_cthw": [3, 50, 224, 224],
        "expected_total_params": exp5a_model.EXPECTED_TOTAL_PARAMS,
        "expected_trainable_params": exp5a_model.EXPECTED_TOTAL_PARAMS,
    }
    if "preregistered_protocol" in plan and isinstance(plan["preregistered_protocol"], dict):
        proto_crit = plan["preregistered_protocol"].get("promotion_criteria_for_followup_candidates")
        if isinstance(proto_crit, dict):
            proto_crit["primary_gate"] = (
                "governed_exclusively_by_preregistered_promotion_thresholds_"
                "(mp0_mp1_recall_mandatory_disclosure_only)"
            )
    plan["runtime_delta_vs_control"] = {
        **deepcopy(parent_disk["runtime_delta_vs_control"]),
        "validation_bit_exact_tensor_sha256_enforced_per_sample": False,
        "historical_120x160_tensor_sha256_match_claimed": False,
        "source_video_sha256_verified_per_sample": True,
        "runtime_224x224_tensor_sha256_recomputed_in_collator": True,
    }
    plan.update(
        execution_schema=EXECUTION_SCHEMA,
        variant=exp5a_model.VARIANT,
        normalization_policy=exp5a_model.NORM_POLICY,
        input_resolution_hw=[224, 224],
        preprocessing_order="preproc_3_1_native320x240_then_direct_inter_area_224x224_then_train_only_spatial_aug",
        spatial_augmentation=aug224.POLICY,
        spatial_policy_sha256=aug224.POLICY_SHA,
        purpose="exp5a_full_frame_224x224_inter_area_input_spec_comparison_on_promoted_s24_3_1_single_head_baseline",
        model_display_name="Swin3D-T 八類＋3.1（Exp 5A：整幀 224×224 INTER_AREA 輸入規格比較）",
        parent_s24_3_1_baseline_run=str(PARENT_P31_RUN),
        parent_s24_3_1_baseline_plan_sha256=parent_sha,
        preregistered_promotion=preregistered_promotion,
        allowed_run_directory=str(RUN),
        gpu_policy=gpu_policy_mod.make_gpu_policy(),
        automatic_next_arm=False,
        automatic_restart=False,
        test_records_included=False,
    )
    hashes = deepcopy(parent_disk["code_sha256"])
    for p in sorted((ROOT / "development/swin3d_t_eight_class_exp5a_224_v1").glob("*.py")):
        hashes[str(p.relative_to(ROOT))] = original.sha(p)
    hashes["development/swin3d_t_binary50_spatial_224_v1/augment.py"] = original.sha(
        ROOT / "development/swin3d_t_binary50_spatial_224_v1/augment.py"
    )
    hashes["development/swin3d_t_binary50_spatial_224_v1/model.py"] = original.sha(
        ROOT / "development/swin3d_t_binary50_spatial_224_v1/model.py"
    )
    plan["code_sha256"] = dict(sorted(hashes.items()))
    labels.require_revision_identity(plan)
    preproc_data.require_preproc_identity(plan, expected_mode=CANONICAL_MODE)
    return plan


def build_plan(*, require_verify=True):
    plan = _base_plan()
    if require_verify:
        rep = original.read(VERIFY_REPORT)
        need(
            rep.get("status") == "PASS_EXP5A_VERIFY"
            and rep.get("variant") == exp5a_model.VARIANT
            and rep.get("all_12_blocks_full_8x7x7_no_clipping") is True
            and rep.get("upstream_swin3d_t_224_exact_parity") is True
            and rep.get("real_clip_train_val_224_pipeline_passed") is True
            and rep.get("gpu_deterministic_forward_backward_passed") is True
            and rep.get("head_weight_matches_s24_3_1_baseline") is True
            and rep.get("cpu_rng_parity_vs_baseline_passed") is True
            and rep.get("cuda_rng_parity_vs_baseline_passed") is True
            and rep.get("test_rejection_passed") is True
            and rep.get("test_video_opens") == 0,
            "Missing or mismatched Exp 5A verify report",
        )
        plan["exp5a_verify_acceptance"] = {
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
        "Exp 5A plan identity mismatch",
    )
    need(plan == build_plan(require_verify=True), "Code, runtime, or plan changed")


def new_run_path(variant):
    need(variant == exp5a_model.VARIANT, f"Unexpected variant: {variant}")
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


def install_exp5a_training_mode():
    loop_core.training_mode = exp5a_model.training_mode
    base_runtime.core.training_mode = exp5a_model.training_mode
    runtime.training_mode = exp5a_model.training_mode
    aca_engine.training_mode = exp5a_model.training_mode


def execute(plan_path, expected_hash, *, resume=False):
    install_exp5a_training_mode()
    original.verify_plan = verify_plan
    original.run_path = new_run_path
    original.require_predecessor = _predecessor
    original.assert_idle_gpu = gpu_policy_mod.assert_idle_gpu
    original.initialized = exp5a_model.initialized
    original.rt = SimpleNamespace(
        **{
            **vars(runtime),
            "VerifiedDataset": exp5a_data.SwinEightClassPreproc31Res224Dataset,
            "EpochStream": exp5a_data.SwinEightClassPreproc31Res224EpochStream,
            "TrainingLoop": Exp5ARes224TrainingLoop,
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
                "variant": exp5a_model.VARIANT,
                "input_resolution_hw": [224, 224],
                "total_params": exp5a_model.EXPECTED_TOTAL_PARAMS,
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
