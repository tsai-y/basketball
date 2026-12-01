"""Worktree-safe Step 1 CLI: prepare / start / resume for ACA 8-class + Section 3.1.

Derives the canonical Step 1 plan directly from the pinned historical control
plan (`aca_labelrev1_launch_plan_20261121_v1/plan.json`, SHA 9c405ffb...373d)
after verifying:
  1. All 40 historical control code_sha256 entries match this worktree.
  2. Current runtime_identity() matches the historical control runtime 100%.
  3. Completed historical control run matches its pinned plan and selection rules.
  4. Step 0, Step 0b, and Step 1 bounded GPU readiness (5/8) all passed and all
     7 readiness-tested aca_preproc_v1 source files remain byte-identical.

Default `prepare` command never creates a model, never decodes videos, and
never runs optimizer updates.
"""
import argparse
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

from development.aca_eight_class_data_v1 import formal_train as baseline_formal
from development.aca_reconstruction_v2 import formal_train as original
from development.aca_reconstruction_v2 import training_runtime as runtime
from development.aca_spatial_pair_v1 import formal_train as gpu_policy_mod
from development.adjudicated_input_v1 import adapter as labels
from . import data as pd
from . import formal_train as ft
from . import preproc

ROOT = ft.ROOT
CONTROL_PLAN_SHA = "9c405ffba9496844b2b4a86dea36f972192a5280b7c6288987cce593a07d373d"
EXTRA_GPU_POLICY_DEPS = (
    "development/aca_spatial_pair_v1/formal_train.py",
    "development/aca_spatial_v1/formal_train.py",
)
GPU_READINESS_IMMUTABLE_CORE = (
    "development/aca_preproc_v1/__init__.py",
    "development/aca_preproc_v1/acceptance.py",
    "development/aca_preproc_v1/data.py",
    "development/aca_preproc_v1/preproc.py",
    "development/aca_preproc_v1/supplement_cpu.py",
)
need = original.need


def build_plan():
    control = original.read(ft.HISTORICAL_CONTROL_PLAN)
    need(original.core.plan_digest(control) == CONTROL_PLAN_SHA,
         "Pinned historical 8-class control plan SHA mismatch")
    # Verify completed historical control run integrity
    original.completed_result(ft.HISTORICAL_CONTROL_RUN, control)
    # Verify all 40 historical source files match in this worktree
    for rel, expected in control["code_sha256"].items():
        need(original.sha(ROOT / rel) == expected, f"Historical control source mismatch: {rel}")
    # Verify live runtime matches historical control runtime 100%
    cur_rt = baseline_formal.runtime_identity()
    need(cur_rt == control["runtime"], "Current runtime differs from historical 8-class control")
    # Verify labelrev1 manifest/reference matches pinned control
    rev = labels.LabelRevision()
    need(control["train_ids"] == list(rev._manifest["train_ids"])
         and control["validation_ids"] == list(rev._manifest["validation_ids"])
         and control["reference"] == rev._manifest["reference"],
         "labelrev1 split/reference mismatch")

    step0 = original.read(ft.STEP0_CPU_REPORT)
    need(step0["status"] == "PASS_CPU_ONLY"
         and step0["policy_sha256"] == preproc.POLICY_SHA
         and step0["checks"]["bypass_matches_historical_tensor_sha256"] == "32/32",
         "Step 0 CPU acceptance invalid")
    step0b = original.read(ft.STEP0B_CPU_REPORT)
    need(step0b["status"] == "PASS_CPU_SUPPLEMENT"
         and step0b["policy_sha256"] == preproc.POLICY_SHA
         and step0b["checks"]["gap1_collator_to_loop_batch"] == "PASS"
         and step0b["checks"]["gap2_synthetic_320x240_validation_e2e"] == "PASS"
         and step0b["checks"]["gap3_spawn_prefetch_generator_rng"] == "PASS",
         "Step 0b CPU supplement invalid")
    rd = original.read(ft.READINESS_REPORT)
    need(rd["status"] == "PASS_BOUNDED_GPU_READINESS"
         and rd["policy_sha256"] == preproc.POLICY_SHA
         and rd["optimizer_updates_planned"] == 5
         and rd["optimizer_updates_total"] <= 8
         and rd["formal_training_started"] is False
         and rd["temporary_checkpoints_removed"] is True
         and all(rd["checks"]["continuous_vs_resumed_nonempty_best_6of6"].values()),
         "Step 1 bounded GPU readiness invalid")
    # Verify GPU-tested preprocessing/data core files remain byte-identical to readiness
    for rel in GPU_READINESS_IMMUTABLE_CORE:
        need(original.sha(ROOT / rel) == rd["code_sha256"][rel],
             f"GPU-readiness core source changed: {rel}")

    final_cpu = original.read(ft.FINAL_CPU_REPORT)
    need(final_cpu["status"] == "PASS_FINAL_CPU_CLOSURE"
         and final_cpu["policy_sha256"] == preproc.POLICY_SHA
         and final_cpu["checks"]["formal_resume_positive_and_negative"] == "PASS"
         and final_cpu["checks"]["actual_loop_selection_boundaries"] == "PASS"
         and final_cpu["checks"]["step0b_three_gaps_on_final_code"] == "PASS"
         and final_cpu["gpu_readiness_preserved"]["readiness_report_sha256"] == original.sha(ft.READINESS_REPORT),
         "Final CPU closure acceptance invalid")
    for rel, expected in final_cpu["code_sha256"].items():
        need(original.sha(ROOT / rel) == expected, f"Final-CPU-verified source changed: {rel}")

    plan = deepcopy(control)
    plan.update(
        execution_schema=ft.EXECUTION_SCHEMA,
        purpose="single_factor_section_3_1_native320x240_median3_lab_clahe_suite_on_aca_eight_class",
        historical_control_run=str(ft.HISTORICAL_CONTROL_RUN),
        historical_control_plan_sha256=CONTROL_PLAN_SHA,
        preprocessing=deepcopy(preproc.POLICY),
        preprocessing_version=preproc.VERSION,
        preprocessing_policy_sha256=preproc.POLICY_SHA,
        preprocessing_mode=ft.CANONICAL_MODE,
        input_contract_sha256=None,
        fixed_uniform_tensor_match_claimed=False,
        pixel_contract_parent_sha256=labels.f.CONTRACT_SHA256,
        allowed_run_directory=str(ft.RUN),
        gpu_policy=gpu_policy_mod.make_gpu_policy(),
        execution_order=["aca"],
        automatic_next_arm=False,
        automatic_restart=False,
        initialization="fresh_fixed_ImageNet_V1_no_trained_weights",
        step0_cpu_acceptance={
            "path": str(ft.STEP0_CPU_REPORT),
            "sha256": original.sha(ft.STEP0_CPU_REPORT),
        },
        step0b_cpu_supplement={
            "path": str(ft.STEP0B_CPU_REPORT),
            "sha256": original.sha(ft.STEP0B_CPU_REPORT),
        },
        gpu_readiness_acceptance={
            "path": str(ft.READINESS_REPORT),
            "sha256": original.sha(ft.READINESS_REPORT),
        },
        final_cpu_closure_acceptance={
            "path": str(ft.FINAL_CPU_REPORT),
            "sha256": original.sha(ft.FINAL_CPU_REPORT),
        },
    )
    hashes = deepcopy(control["code_sha256"])
    for rel in EXTRA_GPU_POLICY_DEPS:
        hashes[rel] = original.sha(ROOT / rel)
    for p in sorted((ROOT / "development/aca_preproc_v1").glob("*.py")):
        hashes[str(p.relative_to(ROOT))] = original.sha(p)
    plan["code_sha256"] = dict(sorted(hashes.items()))
    labels.require_revision_identity(plan)
    pd.require_preproc_identity(plan, expected_mode=ft.CANONICAL_MODE)
    return plan


def verify_plan(plan, expected_hash):
    labels.require_revision_identity(plan)
    pd.require_preproc_identity(plan, expected_mode=ft.CANONICAL_MODE)
    need(plan.get("execution_schema") == ft.EXECUTION_SCHEMA
         and original.core.plan_digest(plan) == expected_hash,
         "Section 3.1 ACA plan identity mismatch")
    need(plan == build_plan(),
         "Code, runtime, preprocessing policy, or numerical protocol changed")


def execute(plan_path, expected_hash, *, resume=False):
    original.verify_plan = verify_plan
    original.run_path = ft.new_run_path
    original.require_predecessor = ft._predecessor
    original.assert_idle_gpu = gpu_policy_mod.assert_idle_gpu
    original.rt = SimpleNamespace(**{
        **vars(runtime),
        "VerifiedDataset": ft.PreprocFormalDataset,
        "EpochStream": ft.PreprocEpochStream,
        "TrainingLoop": ft.PreprocTrainingLoop,
    })
    return original.execute(plan_path, expected_hash, ft.RUN, resume=resume)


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
            "run_directory": str(ft.RUN),
            "historical_control_run": str(ft.HISTORICAL_CONTROL_RUN),
            "historical_control_plan_sha256": CONTROL_PLAN_SHA,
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
