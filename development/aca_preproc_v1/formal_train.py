"""Isolated Step 1 formal launcher: ACA 8-class (labelrev1) + Section 3.1 preprocessing.

Strict single-factor input-suite comparison against historical
`aca_reconstruction_v2_aca_seed20261024_labelrev1_v1`:
  - Reuses the unchanged historical ACA 8-class numerical loop, fresh ImageNet V1
    initialization, original 8-class BN policy (NOT binary TSCI BN momentum=0.01),
    optimizer, LR, clipping, micro=1/effective=16/tail=8, max_epochs, patience,
    and lowest full validation CE selection.
  - Only changes the input stream: both train and validation apply deterministic
    native-320x240 Section 3.1 (`mode="median_clahe"`) before INTER_AREA resize.
  - Default CLI preparation never trains and never uses CUDA.
"""
import argparse
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import torch

from development.aca_eight_class_data_v1 import training_runtime as base_runtime
from development.aca_reconstruction_v2 import formal_train as original
from development.aca_reconstruction_v2 import training_runtime as runtime
from development.aca_revised_formal_v1 import formal_train as revised
from development.aca_spatial_pair_v1 import formal_train as gpu_policy_mod
from development.adjudicated_input_v1 import adapter as labels
from . import data as pd
from . import preproc

ROOT = labels.f.ROOT
CURRENT = labels.CURRENT
RUN = CURRENT / "aca_reconstruction_v2_aca_preproc31_seed20261024_labelrev1_v1"
HISTORICAL_CONTROL_RUN = CURRENT / "aca_reconstruction_v2_aca_seed20261024_labelrev1_v1"
HISTORICAL_CONTROL_PLAN = CURRENT / "aca_labelrev1_launch_plan_20261121_v1/plan.json"
STEP0_CPU_REPORT = CURRENT / "aca_preproc_3_1_cpu_acceptance_20261128_v1/cpu_report.json"
STEP0B_CPU_REPORT = CURRENT / "aca_preproc_3_1_cpu_supplement_20261128_v1/supplement_report.json"
FINAL_CPU_REPORT = CURRENT / "aca_preproc_3_1_cpu_final_20261128_v1/final_cpu_report.json"
READINESS_REPORT = CURRENT / "aca_preproc_3_1_eight_class_readiness_20261128_v1/readiness_report.json"
EXECUTION_SCHEMA = "aca_preproc_3_1_eight_class_formal_v1"
CANONICAL_MODE = "median_clahe"
need = original.need


def verify_checkpoint_identity(raw_payload, plan, *, expected_mode=CANONICAL_MODE):
    """Shared top-level checkpoint identity verifier used by both formal and readiness loops."""
    need(isinstance(raw_payload, dict), "Checkpoint payload must be a mapping")
    need(
        raw_payload.get("data_version") == plan["data_version"]
        and raw_payload.get("label_revision_sha256") == plan["label_revision_sha256"]
        and raw_payload.get("preprocessing_version") == plan["preprocessing_version"]
        and raw_payload.get("preprocessing_policy_sha256") == plan["preprocessing_policy_sha256"]
        and raw_payload.get("preprocessing_mode") == expected_mode,
        "Checkpoint top-level preprocessing/revision identity mismatch",
    )


class PreprocFormalDataset(pd.PreprocAdjudicatedDataset):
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


class PreprocEpochStream(base_runtime.EpochStream):
    """Epoch-aware worker stream using PreprocCollator(mode='median_clahe') and spawn/prefetch=2."""
    def __init__(self, datasets, plan, state_getter, *, workers=2):
        labels.require_revision_identity(plan)
        pd.require_preproc_identity(plan, expected_mode=CANONICAL_MODE)
        super().__init__(
            datasets,
            plan,
            state_getter,
            collate=pd.PreprocCollator(mode=CANONICAL_MODE),
            workers=workers,
        )


class PreprocTrainingLoop(runtime.TrainingLoop):
    """Unchanged historical 8-class TrainingLoop wrapped with strict Section 3.1 guards."""
    def __init__(self, model, plan, fetch, checkpoint, run_id, *, publish=None):
        labels.require_revision_identity(plan)
        pd.require_preproc_identity(plan, expected_mode=CANONICAL_MODE)
        need(plan.get("execution_schema") == EXECUTION_SCHEMA and plan["variant"] == "aca",
             "Only Section 3.1 ACA eight-class plans accepted")
        revision = labels.LabelRevision()

        def guarded_fetch(split, index):
            batch = fetch(split, index)
            labels.require_revision_identity(batch)
            pd.require_preproc_identity(batch, expected_mode=CANONICAL_MODE)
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
                and p_meta.get("mode") == CANONICAL_MODE,
                "Record preprocessing metadata mismatch",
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
        pd.require_preproc_identity(self.plan, expected_mode=CANONICAL_MODE)
        need(self.plan.get("execution_schema") == EXECUTION_SCHEMA,
             "Wrong execution_schema on resume")
        raw = torch.load(self.checkpoint, map_location="cpu", weights_only=True)
        verify_checkpoint_identity(raw, self.plan, expected_mode=CANONICAL_MODE)
        return super().resume()


def _base_plan_from_revised():
    """Derive canonical Step 1 plan from historical 8-class labelrev1 plan without GPU readiness gate."""
    parent = revised.build_plan()
    control_disk = original.read(HISTORICAL_CONTROL_PLAN)
    control_sha = original.core.plan_digest(control_disk)
    need(original.core.plan_digest(parent) == control_sha,
         "Derived historical 8-class labelrev1 plan differs from pinned launch plan")
    plan = deepcopy(parent)
    plan.update(
        execution_schema=EXECUTION_SCHEMA,
        purpose="single_factor_section_3_1_native320x240_median3_lab_clahe_suite_on_aca_eight_class",
        historical_control_run=str(HISTORICAL_CONTROL_RUN),
        historical_control_plan_sha256=control_sha,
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
    )
    hashes = deepcopy(parent["code_sha256"])
    for p in sorted((ROOT / "development/aca_preproc_v1").glob("*.py")):
        hashes[str(p.relative_to(ROOT))] = original.sha(p)
    plan["code_sha256"] = dict(sorted(hashes.items()))
    labels.require_revision_identity(plan)
    pd.require_preproc_identity(plan, expected_mode=CANONICAL_MODE)
    return plan


def build_plan(*, require_readiness=True):
    """Build full formal Step 1 plan, pinning Step 0, Step 0b, and (when required) GPU readiness."""
    plan = _base_plan_from_revised()
    step0 = original.read(STEP0_CPU_REPORT)
    need(step0["status"] == "PASS_CPU_ONLY"
         and step0["policy_sha256"] == preproc.POLICY_SHA
         and step0["checks"]["bypass_matches_historical_tensor_sha256"] == "32/32",
         "Missing or mismatched Step 0 CPU acceptance")
    plan["step0_cpu_acceptance"] = {
        "path": str(STEP0_CPU_REPORT),
        "sha256": original.sha(STEP0_CPU_REPORT),
    }
    step0b = original.read(STEP0B_CPU_REPORT)
    need(step0b["status"] == "PASS_CPU_SUPPLEMENT"
         and step0b["policy_sha256"] == preproc.POLICY_SHA
         and step0b["checks"]["gap1_collator_to_loop_batch"] == "PASS"
         and step0b["checks"]["gap2_synthetic_320x240_validation_e2e"] == "PASS"
         and step0b["checks"]["gap3_spawn_prefetch_generator_rng"] == "PASS",
         "Missing or mismatched Step 0b CPU supplement")
    plan["step0b_cpu_supplement"] = {
        "path": str(STEP0B_CPU_REPORT),
        "sha256": original.sha(STEP0B_CPU_REPORT),
    }
    if require_readiness:
        rd = original.read(READINESS_REPORT)
        need(rd["status"] == "PASS_BOUNDED_GPU_READINESS"
             and rd["policy_sha256"] == preproc.POLICY_SHA
             and rd["optimizer_updates_total"] <= 8
             and rd["optimizer_updates_planned"] == 5,
             "Missing or mismatched Step 1 bounded GPU readiness")
        for rel, expected in rd["code_sha256"].items():
            need(original.sha(ROOT / rel) == expected, f"Readiness-tested source changed: {rel}")
        plan["gpu_readiness_acceptance"] = {
            "path": str(READINESS_REPORT),
            "sha256": original.sha(READINESS_REPORT),
        }
    return plan


def verify_plan(plan, expected_hash):
    labels.require_revision_identity(plan)
    pd.require_preproc_identity(plan, expected_mode=CANONICAL_MODE)
    need(plan.get("execution_schema") == EXECUTION_SCHEMA
         and original.core.plan_digest(plan) == expected_hash,
         "Section 3.1 ACA plan identity mismatch")
    need(plan == build_plan(require_readiness=True),
         "Code, runtime, preprocessing policy, or numerical protocol changed")


def new_run_path(variant):
    need(variant == "aca", "Only the single ACA eight-class arm is available")
    return RUN


def _predecessor(plan):
    labels.require_revision_identity(plan)
    pd.require_preproc_identity(plan, expected_mode=CANONICAL_MODE)
    control_plan = original.read(HISTORICAL_CONTROL_RUN / "plan.json")
    need(original.core.plan_digest(control_plan) == plan["historical_control_plan_sha256"],
         "Historical 8-class control plan mismatch")
    original.completed_result(HISTORICAL_CONTROL_RUN, control_plan)


def execute(plan_path, expected_hash, *, resume=False):
    original.verify_plan = verify_plan
    original.run_path = new_run_path
    original.require_predecessor = _predecessor
    original.assert_idle_gpu = gpu_policy_mod.assert_idle_gpu
    original.rt = SimpleNamespace(**{
        **vars(runtime),
        "VerifiedDataset": PreprocFormalDataset,
        "EpochStream": PreprocEpochStream,
        "TrainingLoop": PreprocTrainingLoop,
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
        plan = build_plan(require_readiness=True)
        observed = gpu_policy_mod.assert_idle_gpu(plan["gpu_policy"])
        path = original.safe_new_directory(args.output)
        runtime.atomic_json(path / "plan.json", plan)
        runtime.atomic_json(path / "review.json", {
            "status": "prepared_not_started",
            "at_taiwan": runtime.now(),
            "plan_sha256": original.core.plan_digest(plan),
            "gpu_processes": observed,
            "run_directory": str(RUN),
            "model_instances": 0,
            "video_decodes": 0,
            "optimizer_updates": 0,
            "automatic_restart": False,
        })
        print(original.core.plan_digest(plan), flush=True)
    else:
        execute(args.plan, args.plan_sha256, resume=(args.command == "resume"))


if __name__ == "__main__":
    main()
