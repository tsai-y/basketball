"""Isolated Exp 7A-s25 launcher: R(2+1)D-18 cross-seed confirmation (seed=20261025, native 240x320).

Strict compliance with Codex Exp 7A-s25 execution contract:
  - Mother plan template: completed Exp 7A s24 plan
    (`canonical SHA = c1bda8fde4ae726eae9366ed9d7b278561f3be86367a8a2617560aac56213f07`).
  - Locked Comparisons A & B + both Swin logits SHA-256 recorded in plan.json before launch:
      * A (same-seed single model): CNN s25 vs Exp 5C Swin s25 Ep 8
        (`val_ce < 0.7330397489316173` AND `macro_f1 >= 0.7060931662541574`).
      * B (primary 50:50 fusion): Swin s25 + CNN s25 vs Swin s25 + Swin s24
        (`val_ce < 0.634025` AND `macro_f1 >= 0.7390`, evaluated on unrounded candidate values).
  - Explicit effective_input_contract & historical_inherited_field_disclosures superseding legacy
    inherited resize strings (e.g. `temporal_sampling.spatial`).
  - Rejects s24 metadata and s24 checkpoints.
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
from development.r2plus1d_18_eight_class_exp7a_v1 import augment as aug_r2p1d
from development.r2plus1d_18_eight_class_exp7a_v1 import formal_train as s24_exp7a
from development.swin3d_t_eight_class_exp5a2_224_ls005_v1 import formal_train as ls_helper
from . import data as s25_data
from . import model as s25_model

ROOT = labels.f.ROOT
CURRENT = labels.CURRENT
RUN = CURRENT / "r2plus1d_18_eight_class_preproc31_exp7a_native240x320_ls005_seed20261025_labelrev1_v1"
S24_EXP7A_RUN = s24_exp7a.RUN
S24_EXP7A_LAUNCH_PLAN = CURRENT / "r2plus1d_18_eight_class_exp7a_launch_20261207_v1/plan.json"
S24_EXP7A_PLAN_SHA = "c1bda8fde4ae726eae9366ed9d7b278561f3be86367a8a2617560aac56213f07"

SWIN_S24_LOGITS = CURRENT / "swin3d_t_eight_class_preproc31_exp5c_native240x320_ls005_seed20261024_val_diagnostic_20261206_v1/per_clip_logits.jsonl"
SWIN_S25_LOGITS = CURRENT / "swin3d_t_eight_class_preproc31_exp5c_native240x320_ls005_seed20261025_val_diagnostic_20261207_v1/per_clip_logits.jsonl"
EXPECTED_SWIN_S24_LOGITS_SHA = "06baa7df7094c7f040c584c4de2ad64d062ff951a1301fd5ef84596400e4c498"
EXPECTED_SWIN_S25_LOGITS_SHA = "d9249888239c9668c4de275d64b73a1b45fd8f014cb6ba22a64644dc4493dbde"

VERIFY_REPORT = CURRENT / "r2plus1d_18_eight_class_exp7a_s25_verify_20261209_v1/verify_report.json"
EXECUTION_SCHEMA = "r2plus1d_18_eight_class_exp7a_native240x320_ls005_s25_formal_v1"
CANONICAL_MODE = s25_data.CANONICAL_MODE
TRAIN_LABEL_SMOOTHING = 0.05
VAL_LABEL_SMOOTHING = 0.0
need = original.need


def _build_preregistered_confirmation_s25() -> dict:
    s24_logits_sha = original.sha(SWIN_S24_LOGITS)
    s25_logits_sha = original.sha(SWIN_S25_LOGITS)
    need(s24_logits_sha == EXPECTED_SWIN_S24_LOGITS_SHA, "Locked Swin s24 logits SHA mismatch")
    need(s25_logits_sha == EXPECTED_SWIN_S25_LOGITS_SHA, "Locked Swin s25 logits SHA mismatch")
    return {
        "comparison_type": "cross_seed_cross_architecture_confirmation_s25",
        "epoch_selection_metric": "lowest_full_unsmoothed_eight_class_validation_ce_tie_earlier_epoch",
        "fusion_rule": "exact_50_50_average_of_eight_class_softmax_probabilities_on_aligned_1547_validation_clips",
        "locked_swin_validation_logits": {
            "swin_s24_logits_path": str(SWIN_S24_LOGITS),
            "swin_s24_logits_sha256": s24_logits_sha,
            "swin_s25_logits_path": str(SWIN_S25_LOGITS),
            "swin_s25_logits_sha256": s25_logits_sha,
        },
        "locked_four_row_table_s25": [
            "Swin3D-T s25 single (Exp 5C Swin s25, Ep 8)",
            "R(2+1)D-18 s25 single (Exp 7A-s25)",
            "Swin3D-T s25 + R(2+1)D-18 s25 (50:50 heterogeneous softmax average)",
            "Swin3D-T s25 + Swin3D-T s24 (50:50 homogeneous softmax average benchmark)",
        ],
        "comparison_A_same_seed_single_model": {
            "candidate": "R(2+1)D-18 s25 single",
            "baseline": "Exp 5C Swin3D-T s25 Ep 8",
            "baseline_exact_val_ce": 0.7330397489316173,
            "baseline_exact_macro_f1": 0.7060931662541574,
            "pass_rule_both_required": {
                "val_ce_lt": 0.7330397489316173,
                "macro_f1_ge": 0.7060931662541574,
            },
            "status_note": "newly_registered_for_s25",
        },
        "comparison_B_primary_50_50_fusion": {
            "candidate": "Swin3D-T s25 + R(2+1)D-18 s25 (50:50)",
            "baseline": "Swin3D-T s25 + Swin3D-T s24 (50:50)",
            "baseline_full_recomputed_val_ce": 0.6340251956690773,
            "baseline_full_recomputed_macro_f1": 0.7390067492342894,
            "registered_pass_rule_both_required_unrounded_candidate": {
                "val_ce_lt": 0.634025,
                "macro_f1_ge": 0.7390,
            },
            "status_note": "inherited_from_s24_contract",
        },
        "adjudication_precedence": (
            "A and B are adjudicated independently; per-game wins, Accuracy, derived binary metrics, "
            "and secondary LOGO-8 never substitute for the registered CE + Macro-F1 gates."
        ),
    }


def verify_checkpoint_identity(raw_payload, plan):
    need(isinstance(raw_payload, dict), "Checkpoint payload must be a mapping")
    need(
        raw_payload.get("data_version") == plan["data_version"]
        and raw_payload.get("label_revision_sha256") == plan["label_revision_sha256"]
        and raw_payload.get("execution_schema") == EXECUTION_SCHEMA
        and raw_payload.get("seed") == s25_model.SEED
        and raw_payload.get("spatial_policy_sha256") == aug_r2p1d.POLICY_SHA
        and raw_payload.get("preprocessing_mode") == CANONICAL_MODE
        and raw_payload.get("input_resolution_hw") == [240, 320]
        and raw_payload.get("train_label_smoothing") == TRAIN_LABEL_SMOOTHING
        and raw_payload.get("val_label_smoothing") == VAL_LABEL_SMOOTHING
        and raw_payload.get("variant") == s25_model.VARIANT,
        "Checkpoint top-level Exp 7A-s25 identity mismatch (s24 checkpoints rejected)",
    )


class Exp7AR2Plus1D18Seed25TrainingLoop(runtime.TrainingLoop):
    """Audited 8-class TrainingLoop for R(2+1)D-18 seed=20261025 with frozen BN3d stats & LS=0.05."""

    def __init__(self, model, plan, fetch, checkpoint, run_id, *, publish=None):
        labels.require_revision_identity(plan)
        preproc_data.require_preproc_identity(plan, expected_mode=CANONICAL_MODE)
        need(
            plan.get("execution_schema") == EXECUTION_SCHEMA
            and plan.get("variant") == s25_model.VARIANT
            and plan.get("seed") == s25_model.SEED
            and plan.get("train_label_smoothing") == TRAIN_LABEL_SMOOTHING
            and plan.get("val_label_smoothing") == VAL_LABEL_SMOOTHING
            and plan.get("normalization_policy") == s25_model.NORM_POLICY
            and plan.get("temporal_sampling") == sampling.POLICY
            and plan.get("spatial_augmentation") == aug_r2p1d.POLICY
            and plan.get("input_resolution_hw") == [240, 320],
            "Only Exp 7A-s25 native 240x320 plans accepted",
        )
        s25_model.validate_architecture(model)
        revision = labels.LabelRevision()

        def guarded_fetch(split, index):
            batch = fetch(split, index)
            labels.require_revision_identity(batch)
            preproc_data.require_preproc_identity(batch, expected_mode=CANONICAL_MODE)
            need(batch["label_revision_sha256"] == plan["label_revision_sha256"], "Batch/plan revision mismatch")
            need(batch.get("input_resolution_hw") == [240, 320], "Batch input_resolution_hw must be [240, 320]")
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
                need(
                    batch.get("spatial_policy_sha256") == aug_r2p1d.POLICY_SHA
                    and batch.get("seed") == s25_model.SEED,
                    "Missing/mismatched Exp 7A-s25 train spatial policy or seed",
                )
            else:
                need("spatial_policy_sha256" not in batch, "Validation must not carry spatial aug policy")
            return batch

        need(
            plan.get("test_enabled") is False
            and plan["seed"] == s25_model.SEED
            and plan["max_epochs"] == 30
            and plan["patience"] == 5
            and plan["effective"] == 16
            and plan["checkpoint_every"] == 25
            and len(plan["train_ids"]) == 7192
            and len(plan["validation_ids"]) == 1547,
            "Fixed formal seed20261025 8-class scope required",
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
        s25_model.training_mode(model)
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
        eps = float(self.plan["train_label_smoothing"])
        while self.state["epoch"] < self.plan["max_epochs"] and self.state["bad_epochs"] < self.plan["patience"]:
            s25_model.training_mode(self.model)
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
                need(
                    all(not m.training for m in s25_model.bn3d_modules(self.model)),
                    "BN3d escaped eval() during training",
                )
                self.optimizer.zero_grad(set_to_none=True)
                for index in indices:
                    x, y = self._batch("train", index)
                    logits = self.model(x)
                    (ls_helper.summed_ce_label_smoothed(logits, y, eps=eps) / len(indices)).backward()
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
            val_logit_l2_sum = 0.0
            with torch.no_grad():
                for index in range(len(self.plan["validation_ids"])):
                    x, y = self._batch("validation", index)
                    logits = self.model(x)
                    loop_core.summed_ce(logits, y)
                    val_logit_l2_sum += float(logits.detach().float().norm(dim=1).sum().item())
                    validation.add(logits.detach().cpu(), y.cpu())
                    if stop("validation", deepcopy(self.state), index + 1):
                        return "paused"
            candidate = deepcopy(self.state)
            candidate["epoch"] += 1
            candidate["history"].append(
                {
                    "epoch": candidate["epoch"],
                    "val_mean_logit_l2": val_logit_l2_sum / len(self.plan["validation_ids"]),
                    "train": metric.result(),
                    "train_state": loop_core.metrics_state(metric),
                    "validation": validation.result(),
                    "validation_state": loop_core.metrics_state(validation),
                }
            )
            ce = validation.result()["ce"]
            best = self.best_model
            # Strictly `<` so ties retain the earlier epoch.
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
        payload["seed"] = s25_model.SEED
        payload["variant"] = s25_model.VARIANT
        payload["input_resolution_hw"] = [240, 320]
        payload["train_label_smoothing"] = TRAIN_LABEL_SMOOTHING
        payload["val_label_smoothing"] = VAL_LABEL_SMOOTHING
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
        res = super().resume()
        s25_model.training_mode(self.model)
        return res


def _base_plan():
    s24_launch_disk = original.read(S24_EXP7A_LAUNCH_PLAN)
    s24_sha = original.core.plan_digest(s24_launch_disk)
    need(s24_sha == S24_EXP7A_PLAN_SHA, "Mother Exp 7A s24 plan SHA mismatch")
    s24_run_disk = original.read(S24_EXP7A_RUN / "plan.json")
    need(original.core.plan_digest(s24_run_disk) == S24_EXP7A_PLAN_SHA, "Completed Exp 7A s24 run plan mismatch")
    original.completed_result(S24_EXP7A_RUN, s24_run_disk)

    cur_runtime = {**baseline_formal.runtime_identity(), "torchvision": torchvision.__version__}
    need(cur_runtime == s24_launch_disk["runtime"], "Runtime drifted vs Exp 7A s24")

    plan = deepcopy(s24_launch_disk)
    plan.pop("exp7a_verify_acceptance", None)
    plan.pop("preregistered_fusion_comparison", None)
    plan.pop("parent_exp5a_224_run", None)
    plan.pop("parent_exp5a_224_plan_sha256", None)
    plan.pop("parent_promoted_champion_run", None)
    plan.pop("parent_promoted_champion_plan_sha256", None)

    plan["seed"] = s25_model.SEED
    plan["execution_order"] = [s25_model.VARIANT]
    plan["preprocessing_order"] = (
        "preproc_3_1_native320x240_zero_resize_zero_crop_then_train_only_spatial_aug_then_r2plus1d_k400_norm"
    )
    plan["effective_input_contract"] = {
        "input_shape_bcthw": [1, 3, 50, 240, 320],
        "dtype": "float32",
        "native_resolution_hw": [240, 320],
        "resize_applied": False,
        "crop_applied": False,
        "torchvision_weights_transforms_called": False,
        "section_3_1_mode": CANONICAL_MODE,
        "normalization_mean": list(aug_r2p1d.MEAN_R2PLUS1D),
        "normalization_std": list(aug_r2p1d.STD_R2PLUS1D),
    }
    plan["historical_inherited_field_disclosures"] = {
        "temporal_sampling.spatial": (
            "Retained verbatim from protected development.aca_temporal_v1.sampling.POLICY for EpochStream "
            "identity checks; its legacy '160x120' text is superseded by effective_input_contract (native 240x320, zero resize)."
        ),
        "baseline_reuse_and_cpu_verify_acceptance": (
            "Historical lineage pointers inherited from earlier s24 baseline templates; not active resize specs for Exp 7A-s25."
        ),
    }
    plan["runtime_delta_vs_control"] = {
        **deepcopy(s24_launch_disk.get("runtime_delta_vs_control", {})),
        "runtime_224x224_tensor_sha256_recomputed_in_collator": False,
        "runtime_native240x320_tensor_sha256_recomputed_in_collator": True,
    }
    plan["initialization"] = {
        **deepcopy(s24_launch_disk["initialization"]),
        "head": "Linear(512, 8)_isolated_head_seed_20264025_zero_bias",
    }
    plan["preregistered_confirmation_s25"] = _build_preregistered_confirmation_s25()
    plan.update(
        execution_schema=EXECUTION_SCHEMA,
        purpose="exp7a_s25_r2plus1d_18_cross_seed_confirmation_and_50_50_fusion_benchmark_at_native_240x320",
        model_display_name="R(2+1)D-18 八類＋3.1＋原生 240×320＋LS 0.05（Exp 7A-s25 跨種子確認）",
        mother_s24_exp7a_run=str(S24_EXP7A_RUN),
        mother_s24_exp7a_plan_sha256=s24_sha,
        train_label_smoothing=TRAIN_LABEL_SMOOTHING,
        val_label_smoothing=VAL_LABEL_SMOOTHING,
        allowed_run_directory=str(RUN),
        gpu_policy=gpu_policy_mod.make_gpu_policy(),
        automatic_next_arm=False,
        automatic_restart=False,
        test_records_included=False,
    )
    hashes = deepcopy(s24_launch_disk["code_sha256"])
    for p in sorted((ROOT / "development/r2plus1d_18_eight_class_exp7a_s25_v1").glob("*.py")):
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
            rep.get("status") == "PASS_EXP7A_S25_VERIFY"
            and rep.get("seed") == s25_model.SEED
            and rep.get("head_seed") == s25_model.HEAD_SEED
            and rep.get("variant") == s25_model.VARIANT
            and rep.get("pretrained_sha256") == s25_model.WEIGHT_SHA
            and rep.get("head_weight_reproducible_passed") is True
            and rep.get("head_weight_differs_from_cnn_s24_passed") is True
            and rep.get("s25_temporal_and_spatial_match_swin_s25_passed") is True
            and rep.get("s25_order_and_worker_seed_verified_passed") is True
            and rep.get("s24_metadata_and_checkpoint_rejected_passed") is True
            and rep.get("first_conv_received_shape") == [1, 3, 50, 240, 320]
            and rep.get("full_adam_update_eff16_passed") is True
            and rep.get("tail_batch_8_update_passed") is True
            and rep.get("train_to_val_and_resume_bn_invariance_passed") is True
            and rep.get("all_37_bn3d_running_stats_bitwise_unchanged") is True
            and rep.get("conv_bn_affine_head_grads_finite_nonzero_passed") is True
            and rep.get("gpu_deterministic_ls_step_passed") is True
            and rep.get("test_rejection_passed") is True
            and rep.get("test_video_opens") == 0,
            "Missing or mismatched Exp 7A-s25 verify report",
        )
        plan["exp7a_s25_verify_acceptance"] = {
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
        "Exp 7A-s25 plan identity mismatch",
    )
    need(plan == build_plan(require_verify=True), "Code, runtime, or plan changed")


def new_run_path(variant):
    need(variant == s25_model.VARIANT, f"Unexpected variant: {variant}")
    return RUN


def _predecessor(plan):
    labels.require_revision_identity(plan)
    preproc_data.require_preproc_identity(plan, expected_mode=CANONICAL_MODE)
    s24 = original.read(S24_EXP7A_RUN / "plan.json")
    need(original.core.plan_digest(s24) == plan["mother_s24_exp7a_plan_sha256"], "Mother Exp 7A s24 mismatch")
    original.completed_result(S24_EXP7A_RUN, s24)


def install_exp7a_s25_training_mode():
    loop_core.training_mode = s25_model.training_mode
    base_runtime.core.training_mode = s25_model.training_mode
    runtime.training_mode = s25_model.training_mode
    aca_engine.training_mode = s25_model.training_mode


def execute(plan_path, expected_hash, *, resume=False):
    install_exp7a_s25_training_mode()
    original.verify_plan = verify_plan
    original.run_path = new_run_path
    original.require_predecessor = _predecessor
    original.assert_idle_gpu = gpu_policy_mod.assert_idle_gpu
    original.initialized = s25_model.initialized
    original.rt = SimpleNamespace(
        **{
            **vars(runtime),
            "VerifiedDataset": s25_data.R2Plus1D18Preproc31Native240x320Seed25Dataset,
            "EpochStream": s25_data.R2Plus1D18Preproc31Native240x320Seed25EpochStream,
            "TrainingLoop": Exp7AR2Plus1D18Seed25TrainingLoop,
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
                "seed": s25_model.SEED,
                "variant": s25_model.VARIANT,
                "input_resolution_hw": [240, 320],
                "train_label_smoothing": TRAIN_LABEL_SMOOTHING,
                "val_label_smoothing": VAL_LABEL_SMOOTHING,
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
