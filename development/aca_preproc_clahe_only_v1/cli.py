"""Isolated CLI and formal runtime for ACA 8-class + Section 3.1 CLAHE-only ablation.

Single-factor ablation: removes Median(3x3) while retaining native 320x240 LAB L
CLAHE (tileGridSize=(3,3), clipLimit=0.8) on both train and validation before
INTER_AREA resize to 160x120.

Reuses the unchanged historical 8-class ACA numerical loop, fresh ImageNet V1
initialization, original 8-class TSCI BN momentum=0.1, Adam lr=1e-4, FP32,
micro1/effective16/tail8, max_epochs=30, patience=5, lowest full val CE selection.
"""
import argparse
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import torch

from development.aca_eight_class_data_v1 import formal_train as baseline_formal
from development.aca_eight_class_data_v1 import training_runtime as base_runtime
from development.aca_reconstruction_v2 import formal_train as original
from development.aca_reconstruction_v2 import training_runtime as runtime
from development.aca_spatial_pair_v1 import formal_train as gpu_policy_mod
from development.adjudicated_input_v1 import adapter as labels
from . import data as pd
from . import preproc

ROOT = labels.f.ROOT
CURRENT = labels.CURRENT
RUN = CURRENT / "aca_reconstruction_v2_aca_preproc_clahe_only_seed20261024_labelrev1_v1"
HISTORICAL_CONTROL_RUN = CURRENT / "aca_reconstruction_v2_aca_seed20261024_labelrev1_v1"
HISTORICAL_CONTROL_PLAN = CURRENT / "aca_labelrev1_launch_plan_20261121_v1/plan.json"
CONTROL_PLAN_SHA = "9c405ffba9496844b2b4a86dea36f972192a5280b7c6288987cce593a07d373d"
MEDIAN_CLAHE_RUN = CURRENT / "aca_reconstruction_v2_aca_preproc31_seed20261024_labelrev1_v1"
MEDIAN_CLAHE_PLAN_SHA = "dfd8f764a201ea5581b1c78cc3e6fb99c8d2c1daeb614c34dfddcf7ac47a0a60"
CPU_ACCEPTANCE_REPORT = CURRENT / "aca_preproc_clahe_only_cpu_acceptance_20261130_v1/cpu_report.json"
READINESS_REPORT = CURRENT / "aca_preproc_clahe_only_eight_class_readiness_20261130_v1/readiness_report.json"
EXECUTION_SCHEMA = "aca_preproc_3_1_clahe_only_eight_class_formal_v1"
CANONICAL_MODE = preproc.CANONICAL_MODE
EXTRA_GPU_POLICY_DEPS = (
    "development/aca_spatial_pair_v1/formal_train.py",
    "development/aca_spatial_v1/formal_train.py",
)
need = original.need


class ClaheOnlyFormalDataset(pd.ClaheOnlyDataset):
    """Production dataset adapter matching historical VerifiedDataset(source_root, split, ids, reference)."""
    def __init__(self, source_root, split, ids, reference):
        super().__init__(
            source_root=source_root,
            split=split,
            mode=CANONICAL_MODE,
            video_ids=ids,
        )
        need(reference == self.revision._manifest["reference"],
             "Run reference differs from labelrev1 revision")


class ClaheOnlyEpochStream(base_runtime.EpochStream):
    """Epoch-aware worker stream using ClaheOnlyCollator(mode='clahe_only') and spawn/prefetch=2."""
    def __init__(self, datasets, plan, state_getter, *, workers=2):
        labels.require_revision_identity(plan)
        pd.require_clahe_only_identity(plan, expected_mode=CANONICAL_MODE)
        super().__init__(
            datasets,
            plan,
            state_getter,
            collate=pd.ClaheOnlyCollator(mode=CANONICAL_MODE),
            workers=workers,
        )


class ClaheOnlyTrainingLoop(runtime.TrainingLoop):
    """Unchanged historical 8-class TrainingLoop wrapped with strict CLAHE-only guards."""
    def __init__(self, model, plan, fetch, checkpoint, run_id, *, publish=None):
        labels.require_revision_identity(plan)
        pd.require_clahe_only_identity(plan, expected_mode=CANONICAL_MODE)
        need(
            plan.get("execution_schema") == EXECUTION_SCHEMA and plan["variant"] == "aca",
            "Only CLAHE-only ACA eight-class plans accepted",
        )
        revision = labels.LabelRevision()

        def guarded_fetch(split, index):
            batch = fetch(split, index)
            labels.require_revision_identity(batch)
            pd.require_clahe_only_identity(batch, expected_mode=CANONICAL_MODE)
            need(batch["label_revision_sha256"] == plan["label_revision_sha256"],
                 "Batch/plan revision mismatch")
            need(batch["preprocessing_policy_sha256"] == plan["preprocessing_policy_sha256"],
                 "Batch/plan preprocessing policy mismatch")
            vid = plan[split + "_ids"][index]
            ref = revision.record(vid, split)
            need(
                batch["targets"].tolist() == [ref["class_id"]]
                and batch["binary_targets"].tolist() == [ref["binary_label"]]
                and batch["records"][0]["video_id"] == vid
                and batch["records"][0]["original_class"] == ref["original_class"]
                and batch["records"][0]["effective_class"] == ref["effective_class"],
                "Effective training target or provenance mismatch",
            )
            p_meta = batch["records"][0]["metadata"].get("preprocessing", {})
            need(
                p_meta.get("version") == preproc.VERSION
                and p_meta.get("policy_sha256") == preproc.POLICY_SHA
                and p_meta.get("mode") == CANONICAL_MODE
                and p_meta.get("median_enabled") is False,
                "Record CLAHE-only preprocessing metadata mismatch",
            )
            return batch

        super().__init__(model, plan, guarded_fetch, checkpoint, run_id, publish=publish)

    def _payload(self, state=None, best=None):
        payload = super()._payload(state, best)
        payload["data_version"] = self.plan["data_version"]
        payload["label_revision_sha256"] = self.plan["label_revision_sha256"]
        payload["preprocessing_version"] = self.plan["preprocessing_version"]
        payload["preprocessing_policy_sha256"] = self.plan["preprocessing_policy_sha256"]
        payload["preprocessing_mode"] = self.plan["preprocessing_mode"]
        return payload

    def resume(self):
        labels.require_revision_identity(self.plan)
        pd.require_clahe_only_identity(self.plan, expected_mode=CANONICAL_MODE)
        need(self.plan.get("execution_schema") == EXECUTION_SCHEMA,
             "Wrong execution_schema on resume")
        raw = torch.load(self.checkpoint, map_location="cpu", weights_only=True)
        pd.verify_checkpoint_identity(raw, self.plan, expected_mode=CANONICAL_MODE)
        return super().resume()


def package_and_policy_hashes():
    hashes = {}
    for rel in EXTRA_GPU_POLICY_DEPS:
        hashes[rel] = original.sha(ROOT / rel)
    for p in sorted((ROOT / "development/aca_preproc_clahe_only_v1").glob("*.py")):
        hashes[str(p.relative_to(ROOT))] = original.sha(p)
    return dict(sorted(hashes.items()))


def build_plan():
    control = original.read(HISTORICAL_CONTROL_PLAN)
    need(original.core.plan_digest(control) == CONTROL_PLAN_SHA,
         "Pinned historical 8-class control plan SHA mismatch")
    original.completed_result(HISTORICAL_CONTROL_RUN, control)
    for rel, expected in control["code_sha256"].items():
        need(original.sha(ROOT / rel) == expected, f"Historical control source mismatch: {rel}")

    cur_rt = baseline_formal.runtime_identity()
    need(cur_rt == control["runtime"], "Current runtime differs from historical 8-class control")

    rev = labels.LabelRevision()
    need(
        control["train_ids"] == list(rev._manifest["train_ids"])
        and control["validation_ids"] == list(rev._manifest["validation_ids"])
        and control["reference"] == rev._manifest["reference"],
        "labelrev1 split/reference mismatch",
    )

    cpu_rep = original.read(CPU_ACCEPTANCE_REPORT)
    need(
        cpu_rep["status"] == "PASS_CLAHE_ONLY_CPU"
        and cpu_rep["policy_sha256"] == preproc.POLICY_SHA
        and cpu_rep["checks"]["skips_median_and_matches_reference"] == "PASS"
        and cpu_rep["checks"]["synthetic_320x240_train_val_parity"] == "PASS"
        and cpu_rep["checks"]["formal_resume_positive_and_negative"] == "PASS"
        and cpu_rep["checks"]["actual_loop_selection_boundaries"] == "PASS"
        and cpu_rep["checks"]["spawn_prefetch_generator_rng"] == "PASS",
        "CLAHE-only CPU acceptance invalid",
    )
    for rel, expected in cpu_rep["code_sha256"].items():
        need(original.sha(ROOT / rel) == expected, f"CPU-accepted source changed: {rel}")

    rd = original.read(READINESS_REPORT)
    need(
        rd["status"] == "PASS_BOUNDED_GPU_READINESS"
        and rd["policy_sha256"] == preproc.POLICY_SHA
        and rd["optimizer_updates_planned"] == 5
        and rd["optimizer_updates_total"] <= 8
        and rd["formal_training_started"] is False
        and rd["temporary_checkpoints_removed"] is True
        and all(rd["checks"]["continuous_vs_resumed_nonempty_best_6of6"].values()),
        "CLAHE-only bounded GPU readiness invalid",
    )
    for rel, expected in rd["code_sha256"].items():
        need(original.sha(ROOT / rel) == expected, f"Readiness-tested source changed: {rel}")

    plan = deepcopy(control)
    plan.update(
        execution_schema=EXECUTION_SCHEMA,
        purpose="single_factor_section_3_1_native320x240_lab_clahe_only_ablation_on_aca_eight_class",
        historical_control_run=str(HISTORICAL_CONTROL_RUN),
        historical_control_plan_sha256=CONTROL_PLAN_SHA,
        median_clahe_comparison_run=str(MEDIAN_CLAHE_RUN),
        median_clahe_comparison_plan_sha256=MEDIAN_CLAHE_PLAN_SHA,
        preprocessing=deepcopy(preproc.POLICY),
        preprocessing_version=preproc.VERSION,
        preprocessing_policy_sha256=preproc.POLICY_SHA,
        preprocessing_mode=CANONICAL_MODE,
        input_contract_sha256=None,
        fixed_uniform_tensor_match_claimed=False,
        pixel_contract_parent_sha256=labels.f.CONTRACT_SHA256,
        allowed_run_directory=str(RUN),
        gpu_policy=gpu_policy_mod.make_gpu_policy(),
        execution_order=["aca"],
        automatic_next_arm=False,
        automatic_restart=False,
        initialization="fresh_fixed_ImageNet_V1_no_trained_weights",
        cpu_acceptance={
            "path": str(CPU_ACCEPTANCE_REPORT),
            "sha256": original.sha(CPU_ACCEPTANCE_REPORT),
        },
        gpu_readiness_acceptance={
            "path": str(READINESS_REPORT),
            "sha256": original.sha(READINESS_REPORT),
        },
    )
    hashes = deepcopy(control["code_sha256"])
    hashes.update(package_and_policy_hashes())
    plan["code_sha256"] = dict(sorted(hashes.items()))
    labels.require_revision_identity(plan)
    pd.require_clahe_only_identity(plan, expected_mode=CANONICAL_MODE)
    return plan


def verify_plan(plan, expected_hash):
    labels.require_revision_identity(plan)
    pd.require_clahe_only_identity(plan, expected_mode=CANONICAL_MODE)
    need(
        plan.get("execution_schema") == EXECUTION_SCHEMA
        and original.core.plan_digest(plan) == expected_hash,
        "CLAHE-only ACA plan identity mismatch",
    )
    need(plan == build_plan(), "Code, runtime, preprocessing policy, or numerical protocol changed")


def new_run_path(variant):
    need(variant == "aca", "Only the single ACA eight-class arm is available")
    return RUN


def _predecessor(plan):
    labels.require_revision_identity(plan)
    pd.require_clahe_only_identity(plan, expected_mode=CANONICAL_MODE)
    control_plan = original.read(HISTORICAL_CONTROL_RUN / "plan.json")
    need(
        original.core.plan_digest(control_plan) == plan["historical_control_plan_sha256"],
        "Historical 8-class control plan mismatch",
    )
    original.completed_result(HISTORICAL_CONTROL_RUN, control_plan)


def execute(plan_path, expected_hash, *, resume=False):
    original.verify_plan = verify_plan
    original.run_path = new_run_path
    original.require_predecessor = _predecessor
    original.assert_idle_gpu = gpu_policy_mod.assert_idle_gpu
    original.rt = SimpleNamespace(**{
        **vars(runtime),
        "VerifiedDataset": ClaheOnlyFormalDataset,
        "EpochStream": ClaheOnlyEpochStream,
        "TrainingLoop": ClaheOnlyTrainingLoop,
    })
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
        plan = build_plan()
        observed = gpu_policy_mod.assert_idle_gpu(plan["gpu_policy"])
        path = original.safe_new_directory(args.output)
        runtime.atomic_json(path / "plan.json", plan)
        digest = original.core.plan_digest(plan)
        runtime.atomic_json(path / "review.json", {
            "status": "prepared_not_started",
            "at_taiwan": runtime.now(),
            "plan_sha256": digest,
            "gpu_processes": observed,
            "run_directory": str(RUN),
            "historical_control_run": str(HISTORICAL_CONTROL_RUN),
            "historical_control_plan_sha256": CONTROL_PLAN_SHA,
            "median_clahe_comparison_run": str(MEDIAN_CLAHE_RUN),
            "median_clahe_comparison_plan_sha256": MEDIAN_CLAHE_PLAN_SHA,
            "model_instances": 0,
            "video_decodes": 0,
            "optimizer_updates": 0,
            "automatic_restart": False,
        })
        print(digest, flush=True)
    else:
        execute(args.plan, args.plan_sha256, resume=(args.command == "resume"))


if __name__ == "__main__":
    main()
