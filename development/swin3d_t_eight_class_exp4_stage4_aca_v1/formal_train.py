"""Isolated Exp 4 launcher: Swin3D-T 8-class single-head + Section 3.1 + Stage 4 zero-init LSTA + TSCI.

Only change vs promoted champion `swin3d_t_eight_class_preproc31_spatial_seed20261024_labelrev1_v1`
(`plan_sha256 = 679e0a16148674634ec634b150d0d7ee416a4bf3959385920b72a40dbec726c0`):
  - Inserts `Stage4ZeroInitACA` (`y = x + gamma_lsta * LSTA(x) + gamma_tsci * TSCI(x)`,
    with `gamma_lsta = gamma_tsci = 0` at initialization, +855,309 params / +3.07%)
    right after Swin3D-T Stage 4 `norm` + `permute(0, 4, 1, 2, 3)` (`[B, 768, 25, 4, 5]`).
  - Pretrained Kinetics-400 backbone (183 tensors), 8-class single-head weights/bias,
    Section 3.1 Median3+CLAHE, Temporal50+Spatial, Adam(lr=1e-4, wd=0), unsmoothed 8-class CE,
    FP32, micro1/eff16/tail8, seed=20261024, patience=5, and pre-step-1 CPU+CUDA RNG states
    are 100% identical to the promoted champion.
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
from development.aca_spatial_v1 import augment
from development.aca_temporal_v1 import sampling
from development.adjudicated_input_v1 import adapter as labels
from development.swin3d_t_eight_class_preproc31_v1 import data as p31_data
from development.swin3d_t_eight_class_preproc31_v1 import formal_train as parent_p31
from . import model as exp4_model

ROOT = labels.f.ROOT
CURRENT = labels.CURRENT
RUN = CURRENT / "swin3d_t_eight_class_preproc31_exp4_stage4_aca_seed20261024_labelrev1_v1"
PARENT_P31_RUN = parent_p31.RUN
PARENT_P31_PLAN_SHA = "679e0a16148674634ec634b150d0d7ee416a4bf3959385920b72a40dbec726c0"
VERIFY_REPORT = CURRENT / "swin3d_t_eight_class_exp4_stage4_aca_verify_20261204_v1/verify_report.json"
EXECUTION_SCHEMA = "swin3d_t_eight_class_exp4_stage4_aca_formal_v1"
CANONICAL_MODE = p31_data.CANONICAL_MODE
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
        and raw_payload.get("spatial_policy_sha256") == augment.POLICY_SHA
        and raw_payload.get("preprocessing_mode") == CANONICAL_MODE
        and raw_payload.get("variant") == exp4_model.VARIANT,
        "Checkpoint top-level Exp 4 identity mismatch",
    )


class Exp4Stage4ACATrainingLoop(runtime.TrainingLoop):
    """Audited 8-class TrainingLoop using Swin3DTStage4ACA and standard unsmoothed 8-class CE."""

    def __init__(self, model, plan, fetch, checkpoint, run_id, *, publish=None):
        labels.require_revision_identity(plan)
        preproc_data.require_preproc_identity(plan, expected_mode=CANONICAL_MODE)
        need(
            plan.get("execution_schema") == EXECUTION_SCHEMA
            and plan.get("variant") == exp4_model.VARIANT
            and plan.get("normalization_policy") == exp4_model.NORM_POLICY
            and plan.get("temporal_sampling") == sampling.POLICY
            and plan.get("spatial_augmentation") == augment.POLICY,
            "Only Exp 4 Stage 4 ACA plans accepted",
        )
        exp4_model.validate_architecture(model)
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
            and plan["seed"] == exp4_model.SEED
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
        exp4_model.training_mode(model)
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

    def _run(self, stop):
        n, b = len(self.plan["train_ids"]), self.plan["effective"]
        while self.state["epoch"] < self.plan["max_epochs"] and self.state["bad_epochs"] < self.plan["patience"]:
            exp4_model.training_mode(self.model)
            order = torch.randperm(
                n, generator=torch.Generator().manual_seed(self.plan["seed"] + self.state["epoch"])
            ).tolist()
            metric = loop_core.restore_metrics(self.state["train_metrics"])
            while self.state["cursor"] < n:
                if stop("train", deepcopy(self.state), self.state["cursor"]):
                    self._save()
                    return "paused"
                start = self.state["cursor"]
                indices = order[start : start + b]
                self.optimizer.zero_grad(set_to_none=True)
                for index in indices:
                    x, y = self._batch("train", index)
                    logits = self.model(x)
                    (loop_core.summed_ce(logits, y) / len(indices)).backward()
                    metric.add(logits.detach().cpu(), y.cpu())
                torch.nn.utils.clip_grad_norm_(
                    [p for p in self.model.parameters() if p.requires_grad],
                    1.0,
                    norm_type=2.0,
                    error_if_nonfinite=True,
                )
                self.optimizer.step()
                self.optimizer.zero_grad(set_to_none=True)
                loop_core.finite_tree(self.model.state_dict())
                loop_core.finite_tree(self.optimizer.state_dict())
                self.state["cursor"] += len(indices)
                self.state["updates"] += 1
                self.state["train_metrics"] = loop_core.metrics_state(metric)
                if self.state["updates"] % self.plan["checkpoint_every"] == 0 or self.state["cursor"] == n:
                    self._save()
            if stop("validation", deepcopy(self.state), 0):
                return "paused"
            self.model.eval()
            validation = loop_core.EightClassMetrics()
            with torch.no_grad():
                for index in range(len(self.plan["validation_ids"])):
                    x, y = self._batch("validation", index)
                    logits = self.model(x)
                    loop_core.summed_ce(logits, y)
                    validation.add(logits.detach().cpu(), y.cpu())
                    if stop("validation", deepcopy(self.state), index + 1):
                        return "paused"
            candidate = deepcopy(self.state)
            candidate["epoch"] += 1
            gl = self.model.stage4_aca.gamma_lsta.detach().float()
            gt = self.model.stage4_aca.gamma_tsci.detach().float()
            candidate["history"].append(
                {
                    "epoch": candidate["epoch"],
                    "gamma_lsta_l2": float(gl.norm().item()),
                    "gamma_lsta_abs_mean": float(gl.abs().mean().item()),
                    "gamma_lsta_abs_max": float(gl.abs().max().item()),
                    "gamma_tsci_l2": float(gt.norm().item()),
                    "gamma_tsci_abs_mean": float(gt.abs().mean().item()),
                    "gamma_tsci_abs_max": float(gt.abs().max().item()),
                    "train": metric.result(),
                    "train_state": loop_core.metrics_state(metric),
                    "validation": validation.result(),
                    "validation_state": loop_core.metrics_state(validation),
                }
            )
            ce = validation.result()["ce"]
            best = self.best_model
            if candidate["best_ce"] is None or ce < candidate["best_ce"]:
                candidate.update(best_ce=ce, best_epoch=candidate["epoch"], bad_epochs=0)
                best = deepcopy(self.model.state_dict())
            else:
                candidate["bad_epochs"] += 1
            candidate.update(cursor=0, train_metrics=loop_core.metrics_state(loop_core.EightClassMetrics()))
            self._save(candidate, best)
            self.state, self.best_model = candidate, best
        return "completed"

    def _payload(self, state=None, best=None):
        payload = super()._payload(state, best)
        payload["execution_schema"] = EXECUTION_SCHEMA
        payload["variant"] = exp4_model.VARIANT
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
    plan["execution_order"] = [exp4_model.VARIANT]
    plan["initialization"] = {
        **deepcopy(parent_disk["initialization"]),
        "variant": exp4_model.VARIANT,
        "stage4_aca": "Stage4ZeroInitACA(SeparableLSTA_T25_seed20262024 + TSCI_seed20263024, zero_init_gamma)",
        "parent_baseline_expected_total_params": parent_disk["initialization"]["expected_total_params"],
        "stage4_aca_expected_params": exp4_model.EXPECTED_STAGE4_ACA_PARAMS,
        "expected_total_params": exp4_model.EXPECTED_TOTAL_PARAMS,
        "expected_trainable_params": exp4_model.EXPECTED_TOTAL_PARAMS,
    }
    if "preregistered_protocol" in plan and isinstance(plan["preregistered_protocol"], dict):
        proto_crit = plan["preregistered_protocol"].get("promotion_criteria_for_followup_candidates")
        if isinstance(proto_crit, dict):
            proto_crit["primary_gate"] = (
                "governed_exclusively_by_preregistered_promotion_thresholds_"
                "(mp0_mp1_recall_mandatory_disclosure_only)"
            )
    plan.update(
        execution_schema=EXECUTION_SCHEMA,
        variant=exp4_model.VARIANT,
        normalization_policy=exp4_model.NORM_POLICY,
        purpose="exp4_stage4_output_pre_pool_zero_init_residual_lsta_tsci_on_promoted_s24_3_1_single_head_baseline",
        model_display_name="Swin3D-T 八類＋3.1（Exp 4：Stage 4 輸出端池化前零初始化殘差 LSTA+TSCI）",
        parent_s24_3_1_baseline_run=str(PARENT_P31_RUN),
        parent_s24_3_1_baseline_plan_sha256=parent_sha,
        stage4_aca_contract={
            "placement": "after_backbone_norm_and_permute_before_avgpool",
            "input_shape_bcthw": [1, exp4_model.STAGE4_CHANNELS, exp4_model.STAGE4_FRAMES, exp4_model.STAGE4_HEIGHT, exp4_model.STAGE4_WIDTH],
            "residual_formula": "y = x + gamma_lsta * lsta(x) + gamma_tsci * tsci(x)",
            "gamma_init": 0.0,
            "lsta_seed": exp4_model.LSTA_SEED,
            "tsci_seed": exp4_model.TSCI_SEED,
            "head_seed": exp4_model.HEAD_SEED,
            "stage4_aca_params": exp4_model.EXPECTED_STAGE4_ACA_PARAMS,
            "total_params": exp4_model.EXPECTED_TOTAL_PARAMS,
        },
        preregistered_promotion=preregistered_promotion,
        allowed_run_directory=str(RUN),
        gpu_policy=gpu_policy_mod.make_gpu_policy(),
        automatic_next_arm=False,
        automatic_restart=False,
        test_records_included=False,
    )
    hashes = deepcopy(parent_disk["code_sha256"])
    for p in sorted((ROOT / "development/swin3d_t_eight_class_exp4_stage4_aca_v1").glob("*.py")):
        hashes[str(p.relative_to(ROOT))] = original.sha(p)
    hashes["development/aca_net_v1/modules.py"] = original.sha(ROOT / "development/aca_net_v1/modules.py")
    plan["code_sha256"] = dict(sorted(hashes.items()))
    labels.require_revision_identity(plan)
    preproc_data.require_preproc_identity(plan, expected_mode=CANONICAL_MODE)
    return plan


def build_plan(*, require_verify=True):
    plan = _base_plan()
    if require_verify:
        rep = original.read(VERIFY_REPORT)
        need(
            rep.get("status") == "PASS_EXP4_VERIFY"
            and rep.get("variant") == exp4_model.VARIANT
            and rep.get("zero_init_eval_logits_exact_parity") is True
            and rep.get("zero_init_train_logits_exact_parity") is True
            and rep.get("step1_gamma_lsta_nonzero_grad") is True
            and rep.get("step1_gamma_tsci_nonzero_grad") is True
            and rep.get("step2_all_lsta_params_nonzero_grad") is True
            and rep.get("step2_all_tsci_params_nonzero_grad") is True
            and rep.get("gpu_deterministic_forward_backward_passed") is True
            and rep.get("head_weight_matches_s24_3_1_baseline") is True
            and rep.get("cpu_rng_parity_vs_baseline_passed") is True
            and rep.get("cuda_rng_parity_vs_baseline_passed") is True
            and rep.get("test_rejection_passed") is True
            and rep.get("test_video_opens") == 0,
            "Missing or mismatched Exp 4 verify report",
        )
        plan["exp4_verify_acceptance"] = {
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
        "Exp 4 plan identity mismatch",
    )
    need(plan == build_plan(require_verify=True), "Code, runtime, or plan changed")


def new_run_path(variant):
    need(variant == exp4_model.VARIANT, f"Unexpected variant: {variant}")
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


def install_exp4_training_mode():
    loop_core.training_mode = exp4_model.training_mode
    base_runtime.core.training_mode = exp4_model.training_mode
    runtime.training_mode = exp4_model.training_mode
    aca_engine.training_mode = exp4_model.training_mode


def execute(plan_path, expected_hash, *, resume=False):
    install_exp4_training_mode()
    original.verify_plan = verify_plan
    original.run_path = new_run_path
    original.require_predecessor = _predecessor
    original.assert_idle_gpu = gpu_policy_mod.assert_idle_gpu
    original.initialized = exp4_model.initialized
    original.rt = SimpleNamespace(
        **{
            **vars(runtime),
            "VerifiedDataset": p31_data.SwinEightClassPreproc31Dataset,
            "EpochStream": p31_data.SwinEightClassPreproc31EpochStream,
            "TrainingLoop": Exp4Stage4ACATrainingLoop,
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
                "variant": exp4_model.VARIANT,
                "stage4_aca_params": exp4_model.EXPECTED_STAGE4_ACA_PARAMS,
                "total_params": exp4_model.EXPECTED_TOTAL_PARAMS,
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
