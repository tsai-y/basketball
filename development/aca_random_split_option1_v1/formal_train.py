"""Isolated formal launcher: Option-1 clip-level random split (train+val only, zero test) on ACA 8-class.

Strict single-factor comparison against game-grouped historical baseline
`aca_reconstruction_v2_aca_seed20261024_labelrev1_v1`:
  - Identical 8,739 train+val clip universe (zero test clips, zero excluded clips)
  - Identical 7,192 train / 1,547 validation per-class counts under `labelrev1`
  - Identical raw 50-frame 160x120 INTER_AREA pixels (verified by pinned tensor_sha256)
  - Identical ACA architecture, fresh ImageNet V1 init, BN momentum=0.1, Adam lr=1e-4,
    micro=1 / effective=16 / tail=8, FP32, seed=20261024, max_epochs=30, patience=5,
    and lowest full 8-class validation CE selection.
  - ONLY changed factor: Game-Grouped Split -> Clip-Level Stratified Random Split.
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
from . import data as opt1_data
from . import split_policy

ROOT = labels.f.ROOT
CURRENT = labels.CURRENT
RUN = CURRENT / "aca_reconstruction_v2_aca_random_split_opt1_seed20261024_labelrev1_v1"
HISTORICAL_CONTROL_RUN = CURRENT / "aca_reconstruction_v2_aca_seed20261024_labelrev1_v1"
HISTORICAL_CONTROL_PLAN = CURRENT / "aca_labelrev1_launch_plan_20261121_v1/plan.json"
HISTORICAL_CONTROL_PLAN_SHA = "9c405ffba9496844b2b4a86dea36f972192a5280b7c6288987cce593a07d373d"
CPU_VERIFY_REPORT = CURRENT / "aca_random_split_option1_verify_20261202_v1/cpu_verify_report.json"
EXECUTION_SCHEMA = "aca_random_split_option1_eight_class_formal_v1"
need = original.need


def verify_checkpoint_identity(raw_payload, plan):
    need(isinstance(raw_payload, dict), "Checkpoint payload must be a mapping")
    need(
        raw_payload.get("data_version") == plan["data_version"]
        and raw_payload.get("label_revision_sha256") == plan["label_revision_sha256"]
        and raw_payload.get("split_schema") == plan["split_schema"]
        and raw_payload.get("split_seed") == plan["split_seed"]
        and raw_payload.get("split_sha256") == plan["split_sha256"],
        "Checkpoint top-level Option-1 split/revision identity mismatch",
    )


class Option1EpochStream(base_runtime.EpochStream):
    """Epoch-aware worker stream using Option1RandomSplitCollator and spawn/prefetch=2."""

    def __init__(self, datasets, plan, state_getter, *, workers=2):
        labels.require_revision_identity(plan)
        split_policy.require_option1_identity(plan)
        super().__init__(
            datasets,
            plan,
            state_getter,
            collate=opt1_data.Option1RandomSplitCollator(),
            workers=workers,
        )


class Option1TrainingLoop(runtime.TrainingLoop):
    """Unchanged historical 8-class TrainingLoop wrapped with Option-1 split guards."""

    def __init__(self, model, plan, fetch, checkpoint, run_id, *, publish=None):
        labels.require_revision_identity(plan)
        split_policy.require_option1_identity(plan)
        need(
            plan.get("execution_schema") == EXECUTION_SCHEMA and plan["variant"] == "aca",
            "Only Option-1 ACA eight-class plans accepted",
        )
        revision = labels.LabelRevision()

        def guarded_fetch(split, index):
            batch = fetch(split, index)
            labels.require_revision_identity(batch)
            split_policy.require_option1_identity(batch, expected_sha=plan["split_sha256"])
            need(batch["label_revision_sha256"] == plan["label_revision_sha256"], "Batch/plan revision mismatch")
            vid = plan[split + "_ids"][index]
            ref_opt1 = plan["reference"][vid]
            need(ref_opt1["split"] == split, "Plan reference split mismatch")
            ref = revision.record(vid, ref_opt1["original_audit_split"])
            need(
                batch["targets"].tolist() == [ref["class_id"]]
                and batch["binary_targets"].tolist() == [ref["binary_label"]]
                and batch["records"][0]["video_id"] == vid
                and batch["records"][0]["original_class"] == ref["original_class"]
                and batch["records"][0]["effective_class"] == ref["effective_class"],
                "Effective training target or provenance mismatch",
            )
            return batch

        super().__init__(model, plan, guarded_fetch, checkpoint, run_id, publish=publish)

    def _payload(self, state=None, best=None):
        payload = super()._payload(state, best)
        payload["data_version"] = self.plan["data_version"]
        payload["label_revision_sha256"] = self.plan["label_revision_sha256"]
        payload["split_schema"] = self.plan["split_schema"]
        payload["split_seed"] = self.plan["split_seed"]
        payload["split_sha256"] = self.plan["split_sha256"]
        return payload

    def resume(self):
        labels.require_revision_identity(self.plan)
        split_policy.require_option1_identity(self.plan)
        need(self.plan.get("execution_schema") == EXECUTION_SCHEMA, "Wrong execution_schema on resume")
        raw = torch.load(self.checkpoint, map_location="cpu", weights_only=True)
        verify_checkpoint_identity(raw, self.plan)
        return super().resume()


def _base_plan():
    control_disk = original.read(HISTORICAL_CONTROL_PLAN)
    control_sha = original.core.plan_digest(control_disk)
    need(
        control_sha == HISTORICAL_CONTROL_PLAN_SHA,
        "Pinned historical 8-class labelrev1 launch plan SHA mismatch",
    )
    # Verify all frozen historical code files remain bit-for-bit unchanged on disk.
    for rel, expected in control_disk["code_sha256"].items():
        need(original.sha(ROOT / rel) == expected, f"Frozen historical code changed: {rel}")
    # Verify live runtime matches historical control on all fields except recorded OpenCV minor version.
    cur_runtime = baseline_formal.runtime_identity()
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

    opt1 = split_policy.build_option1_split()
    plan = deepcopy(control_disk)
    plan.update(
        execution_schema=EXECUTION_SCHEMA,
        purpose="single_factor_option1_clip_random_split_within_trainval_zero_test_diagnostic",
        historical_control_run=str(HISTORICAL_CONTROL_RUN),
        historical_control_plan_sha256=control_sha,
        runtime=cur_runtime,
        runtime_delta_vs_control={
            **runtime_diffs,
            "bit_exact_tensor_sha256_enforced_per_sample": True,
        },
        split_schema=opt1["split_schema"],
        split_seed=opt1["split_seed"],
        split_sha256=opt1["split_sha256"],
        split_diagnostics=opt1["diagnostics"],
        test_records_included=False,
        train_ids=opt1["train_ids"],
        validation_ids=opt1["validation_ids"],
        reference=opt1["reference"],
        input_contract_sha256=labels.f.CONTRACT_SHA256,
        pixel_contract_parent_sha256=labels.f.CONTRACT_SHA256,
        allowed_run_directory=str(RUN),
        gpu_policy=gpu_policy_mod.make_gpu_policy(),
        execution_order=["aca"],
        automatic_next_arm=False,
        automatic_restart=False,
        initialization="fresh_fixed_ImageNet_V1_no_trained_weights",
    )
    hashes = deepcopy(control_disk["code_sha256"])
    for p in sorted((ROOT / "development/aca_random_split_option1_v1").glob("*.py")):
        hashes[str(p.relative_to(ROOT))] = original.sha(p)
    for extra in (
        "development/aca_spatial_pair_v1/formal_train.py",
        "development/aca_spatial_v1/formal_train.py",
    ):
        hashes[extra] = original.sha(ROOT / extra)
    plan["code_sha256"] = dict(sorted(hashes.items()))
    labels.require_revision_identity(plan)
    split_policy.require_option1_identity(plan, expected_sha=opt1["split_sha256"])
    return plan


def build_plan(*, require_cpu_verify=True):
    plan = _base_plan()
    if require_cpu_verify:
        rep = original.read(CPU_VERIFY_REPORT)
        need(
            rep.get("status") == "PASS_CPU_VERIFY"
            and rep.get("split_sha256") == plan["split_sha256"]
            and rep.get("test_rejection_passed") is True
            and rep.get("raw_tensor_match") == "4/4"
            and rep.get("test_video_opens") == 0,
            "Missing or mismatched Option-1 CPU verify report",
        )
        plan["cpu_verify_acceptance"] = {
            "path": str(CPU_VERIFY_REPORT),
            "sha256": original.sha(CPU_VERIFY_REPORT),
        }
    return plan


def verify_plan(plan, expected_hash):
    labels.require_revision_identity(plan)
    split_policy.require_option1_identity(plan)
    need(
        plan.get("execution_schema") == EXECUTION_SCHEMA
        and original.core.plan_digest(plan) == expected_hash,
        "Option-1 plan identity mismatch",
    )
    need(plan == build_plan(require_cpu_verify=True), "Code, runtime, or Option-1 split changed")


def new_run_path(variant):
    need(variant == "aca", "Only single ACA eight-class arm is available")
    return RUN


def _predecessor(plan):
    labels.require_revision_identity(plan)
    split_policy.require_option1_identity(plan)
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
        "VerifiedDataset": opt1_data.Option1RandomSplitDataset,
        "EpochStream": Option1EpochStream,
        "TrainingLoop": Option1TrainingLoop,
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
                "split_sha256": plan["split_sha256"],
                "split_diagnostics": plan["split_diagnostics"],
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
