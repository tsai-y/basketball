"""Isolated Exp 7A launcher: R(2+1)D-18 heterogeneous 3D CNN comparison at native 240x320 + LS=0.05.

Cross-architecture system comparison (NOT a pure single-factor ablation) against promoted Exp 5C:
  - System differences explicitly locked & disclosed:
    1. Backbone: R(2+1)D-18 (Tran et al., CVPR 2018, 31.30M params) vs Swin3D-T (27.86M params).
    2. Pretrained weights: official R2Plus1D_18_Weights.KINETICS400_V1 (locked local SHA-256).
    3. Input normalization: official R(2+1)D K400 mean=(0.43216, 0.394666, 0.37645),
       std=(0.22803, 0.22145, 0.216989); explicitly NO torchvision 128x171 / 112x112 transforms.
    4. Normalization layers: all 37 BN3d layers freeze running_mean/running_var/num_batches_tracked
       (eval() enforced after every model.train()), while affine weight/bias remain trainable.
  - Identical shared protocol: labelrev1 7,192 train / 1,547 val across 8 unseen games, zero test,
    native 240x320 Section 3.1 (zero resize), Temporal50 + identical clip_flip_color_light_v1 draws,
    Adam(lr=1e-4, wd=0), FP32, micro1/eff16/tail8 (450 updates/epoch), max_epochs=30, patience=5,
    train LS=0.05, unsmoothed 8-class Val CE epoch selection, seed=20261024.
  - Primary research question & pre-registered 4-row 50:50 fusion benchmark locked in plan.json.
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
from development.swin3d_t_eight_class_exp5a2_224_ls005_v1 import formal_train as ls_helper
from development.swin3d_t_eight_class_exp5c_native240x320_v1 import formal_train as parent_exp5c
from . import augment as aug_r2p1d
from . import data as exp7a_data
from . import model as exp7a_model

ROOT = labels.f.ROOT
CURRENT = labels.CURRENT
RUN = CURRENT / "r2plus1d_18_eight_class_preproc31_exp7a_native240x320_ls005_seed20261024_labelrev1_v1"
PARENT_EXP5C_S24_RUN = parent_exp5c.RUN
PARENT_EXP5C_S24_PLAN_SHA = "9dece490d677a150027c3ff2850fcabefd8a218eb5df38d26f89f1786ae44120"
PARENT_EXP5C_S25_RUN = CURRENT / "swin3d_t_eight_class_preproc31_exp5c_native240x320_ls005_seed20261025_labelrev1_v1"
PARENT_EXP5C_S25_PLAN_SHA = "fd7c959456c8d856c5559e7088f6ed18a9810e1f963dd7d9161a5cfc1ed06885"
VERIFY_REPORT = CURRENT / "r2plus1d_18_eight_class_exp7a_verify_20261207_v1/verify_report.json"
EXECUTION_SCHEMA = "r2plus1d_18_eight_class_exp7a_native240x320_ls005_formal_v1"
CANONICAL_MODE = exp7a_data.CANONICAL_MODE
TRAIN_LABEL_SMOOTHING = 0.05
VAL_LABEL_SMOOTHING = 0.0
need = original.need


def _build_preregistered_fusion_comparison() -> dict:
    s24_summary = original.read(PARENT_EXP5C_S24_RUN / "summary.json")
    sv24 = s24_summary["selected_validation"]
    return {
        "comparison_type": "cross_architecture_system_comparison_and_heterogeneous_fusion",
        "primary_research_question": (
            "Under the same data and training budget, does adding a 3D CNN (R(2+1)D-18 s24) to Swin3D-T s24 "
            "bring more complementary gain than adding a second Swin3D-T seed (Swin3D-T s25)?"
        ),
        "epoch_selection_metric": "each_model_uses_its_own_lowest_full_unsmoothed_eight_class_validation_ce",
        "fusion_rule": "exact_50_50_average_of_eight_class_softmax_probabilities_on_aligned_1547_validation_clips",
        "locked_four_row_table": [
            "Swin3D-T s24 single (Exp 5C s24)",
            "R(2+1)D-18 s24 single (Exp 7A s24)",
            "Swin3D-T s24 + R(2+1)D-18 s24 (50:50 heterogeneous softmax average)",
            "Swin3D-T s24 + Swin3D-T s25 (50:50 homogeneous softmax average benchmark)",
        ],
        "reference_benchmarks": {
            "swin3d_t_s24_single": {
                "run": str(PARENT_EXP5C_S24_RUN),
                "plan_sha256": PARENT_EXP5C_S24_PLAN_SHA,
                "val_ce": float(sv24["ce"]),
                "eight_class_accuracy": float(sv24["accuracy"]),
                "eight_class_macro_f1": float(sv24["macro_f1"]),
            },
            "swin3d_t_s24_plus_s25_homogeneous_50_50": {
                "s24_plan_sha256": PARENT_EXP5C_S24_PLAN_SHA,
                "s25_plan_sha256": PARENT_EXP5C_S25_PLAN_SHA,
                "val_ce": 0.634025,
                "eight_class_accuracy": 0.793794,
                "eight_class_macro_f1": 0.739007,
                "derived_binary_accuracy": 0.920491,
                "make_roc_auc": 0.971231,
                "brier_score": 0.061061,
                "make_ece_10bin": 0.018826,
            },
        },
        "heterogeneous_fusion_candidate_criterion": {
            "val_ce_lt_homogeneous_50_50": 0.634025,
            "macro_f1_ge_homogeneous_50_50": 0.739007,
            "interpretation": (
                "Only if Swin s24 + R(2+1)D s24 achieves strictly lower unsmoothed 8-class Val CE than "
                "Swin s24 + Swin s25 (< 0.634025) AND at least equal Macro-F1 (>= 0.739007) is it marked "
                "as a fusion candidate worth follow-up confirmation; if only ECE improves, report explicitly "
                "as a calibration trade-off."
            ),
        },
        "mandatory_disclosures": [
            "8-game paired differences",
            "per-model rescued vs broken clip counts",
            "paired mp->2p and 2p->mp error counts",
            "secondary LOGO-8 weighted fusion (disclosing base checkpoints used full validation, not independent test)",
        ],
    }


def verify_checkpoint_identity(raw_payload, plan):
    need(isinstance(raw_payload, dict), "Checkpoint payload must be a mapping")
    need(
        raw_payload.get("data_version") == plan["data_version"]
        and raw_payload.get("label_revision_sha256") == plan["label_revision_sha256"]
        and raw_payload.get("execution_schema") == EXECUTION_SCHEMA
        and raw_payload.get("spatial_policy_sha256") == aug_r2p1d.POLICY_SHA
        and raw_payload.get("preprocessing_mode") == CANONICAL_MODE
        and raw_payload.get("input_resolution_hw") == [240, 320]
        and raw_payload.get("train_label_smoothing") == TRAIN_LABEL_SMOOTHING
        and raw_payload.get("val_label_smoothing") == VAL_LABEL_SMOOTHING
        and raw_payload.get("variant") == exp7a_model.VARIANT,
        "Checkpoint top-level Exp 7A identity mismatch",
    )


class Exp7AR2Plus1D18TrainingLoop(runtime.TrainingLoop):
    """Audited 8-class TrainingLoop for R(2+1)D-18 with frozen BN3d stats & LS=0.05."""

    def __init__(self, model, plan, fetch, checkpoint, run_id, *, publish=None):
        labels.require_revision_identity(plan)
        preproc_data.require_preproc_identity(plan, expected_mode=CANONICAL_MODE)
        need(
            plan.get("execution_schema") == EXECUTION_SCHEMA
            and plan.get("variant") == exp7a_model.VARIANT
            and plan.get("train_label_smoothing") == TRAIN_LABEL_SMOOTHING
            and plan.get("val_label_smoothing") == VAL_LABEL_SMOOTHING
            and plan.get("normalization_policy") == exp7a_model.NORM_POLICY
            and plan.get("temporal_sampling") == sampling.POLICY
            and plan.get("spatial_augmentation") == aug_r2p1d.POLICY
            and plan.get("input_resolution_hw") == [240, 320],
            "Only Exp 7A R(2+1)D-18 native 240x320 plans accepted",
        )
        exp7a_model.validate_architecture(model)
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
                    batch.get("spatial_policy_sha256") == aug_r2p1d.POLICY_SHA,
                    "Missing Exp 7A train spatial policy SHA",
                )
            else:
                need("spatial_policy_sha256" not in batch, "Validation must not carry spatial aug policy")
            return batch

        need(
            plan.get("test_enabled") is False
            and plan["seed"] == exp7a_model.SEED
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
        exp7a_model.training_mode(model)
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
            exp7a_model.training_mode(self.model)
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
                    all(not m.training for m in exp7a_model.bn3d_modules(self.model)),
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
        payload["variant"] = exp7a_model.VARIANT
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
        exp7a_model.training_mode(self.model)
        return res


def _base_plan():
    s24_disk = original.read(PARENT_EXP5C_S24_RUN / "plan.json")
    s24_sha = original.core.plan_digest(s24_disk)
    need(s24_sha == PARENT_EXP5C_S24_PLAN_SHA, "Reference Exp 5C s24 plan SHA mismatch")
    original.completed_result(PARENT_EXP5C_S24_RUN, s24_disk)

    s25_disk = original.read(PARENT_EXP5C_S25_RUN / "plan.json")
    s25_sha = original.core.plan_digest(s25_disk)
    need(s25_sha == PARENT_EXP5C_S25_PLAN_SHA, "Reference Exp 5C s25 plan SHA mismatch")
    original.completed_result(PARENT_EXP5C_S25_RUN, s25_disk)

    cur_runtime = {**baseline_formal.runtime_identity(), "torchvision": torchvision.__version__}
    need(cur_runtime == s24_disk["runtime"], "Runtime drifted vs Exp 5C champion")

    plan = deepcopy(s24_disk)
    plan.pop("exp5c_verify_acceptance", None)
    plan.pop("preregistered_promotion", None)
    plan["preregistered_fusion_comparison"] = _build_preregistered_fusion_comparison()
    plan["initialization"] = {
        "backbone": "R2Plus1D_18_Weights.KINETICS400_V1_strict_400class_load",
        "pretrained_url": exp7a_model.OFFICIAL_KINETICS400_URL,
        "pretrained_local_path": str(exp7a_model.WEIGHTS),
        "pretrained_size_bytes": exp7a_model.WEIGHT_SIZE_BYTES,
        "pretrained_sha256": exp7a_model.WEIGHT_SHA,
        "head": "Linear(512, 8)_isolated_head_seed_20264024_zero_bias",
    }
    plan["system_differences_vs_exp5c_swin3d_t"] = {
        "comparison_type": "cross_architecture_system_comparison_not_pure_single_factor",
        "backbone": "R(2+1)D-18 (31,304,229 params, 3D factorized CNN) vs Swin3D-T (27,856,622 params, 3D Transformer)",
        "pretrained_weights": "R2Plus1D_18_Weights.KINETICS400_V1 vs Swin3D_T_Weights.KINETICS400_V1",
        "input_normalization": {
            "mean": list(aug_r2p1d.MEAN_R2PLUS1D),
            "std": list(aug_r2p1d.STD_R2PLUS1D),
            "torchvision_default_resize_crop_disabled": True,
        },
        "normalization_layer_policy": exp7a_model.NORM_POLICY,
    }
    plan.update(
        execution_schema=EXECUTION_SCHEMA,
        variant=exp7a_model.VARIANT,
        normalization_policy=exp7a_model.NORM_POLICY,
        input_resolution_hw=[240, 320],
        spatial_augmentation=aug_r2p1d.POLICY,
        spatial_policy_sha256=aug_r2p1d.POLICY_SHA,
        updates_per_epoch=450,
        purpose="exp7a_r2plus1d_18_heterogeneous_3d_cnn_comparison_and_50_50_fusion_benchmark_at_native_240x320",
        model_display_name="R(2+1)D-18 八類＋3.1＋原生 240×320＋LS 0.05（Exp 7A：凍結 BN 統計量之異質 3D CNN 對照）",
        reference_exp5c_s24_run=str(PARENT_EXP5C_S24_RUN),
        reference_exp5c_s24_plan_sha256=s24_sha,
        reference_exp5c_s25_run=str(PARENT_EXP5C_S25_RUN),
        reference_exp5c_s25_plan_sha256=s25_sha,
        train_label_smoothing=TRAIN_LABEL_SMOOTHING,
        val_label_smoothing=VAL_LABEL_SMOOTHING,
        allowed_run_directory=str(RUN),
        gpu_policy=gpu_policy_mod.make_gpu_policy(),
        automatic_next_arm=False,
        automatic_restart=False,
        test_records_included=False,
    )
    hashes = deepcopy(s24_disk["code_sha256"])
    for p in sorted((ROOT / "development/r2plus1d_18_eight_class_exp7a_v1").glob("*.py")):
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
            rep.get("status") == "PASS_EXP7A_VERIFY"
            and rep.get("variant") == exp7a_model.VARIANT
            and rep.get("pretrained_sha256") == exp7a_model.WEIGHT_SHA
            and rep.get("pretrained_size_bytes") == exp7a_model.WEIGHT_SIZE_BYTES
            and rep.get("input_resolution_hw") == [240, 320]
            and rep.get("first_conv_received_shape") == [1, 3, 50, 240, 320]
            and rep.get("real_clip_decode_and_draw_parity_passed") is True
            and rep.get("full_adam_update_eff16_passed") is True
            and rep.get("tail_batch_8_update_passed") is True
            and rep.get("train_to_val_and_resume_bn_invariance_passed") is True
            and rep.get("all_37_bn3d_running_stats_bitwise_unchanged") is True
            and rep.get("conv_bn_affine_head_grads_finite_nonzero_passed") is True
            and rep.get("gpu_deterministic_ls_step_passed") is True
            and rep.get("test_rejection_passed") is True
            and rep.get("test_video_opens") == 0,
            "Missing or mismatched Exp 7A verify report",
        )
        plan["exp7a_verify_acceptance"] = {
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
        "Exp 7A plan identity mismatch",
    )
    need(plan == build_plan(require_verify=True), "Code, runtime, or plan changed")


def new_run_path(variant):
    need(variant == exp7a_model.VARIANT, f"Unexpected variant: {variant}")
    return RUN


def _predecessor(plan):
    labels.require_revision_identity(plan)
    preproc_data.require_preproc_identity(plan, expected_mode=CANONICAL_MODE)
    s24 = original.read(PARENT_EXP5C_S24_RUN / "plan.json")
    need(original.core.plan_digest(s24) == plan["reference_exp5c_s24_plan_sha256"], "Exp 5C s24 mismatch")
    original.completed_result(PARENT_EXP5C_S24_RUN, s24)
    s25 = original.read(PARENT_EXP5C_S25_RUN / "plan.json")
    need(original.core.plan_digest(s25) == plan["reference_exp5c_s25_plan_sha256"], "Exp 5C s25 mismatch")
    original.completed_result(PARENT_EXP5C_S25_RUN, s25)


def install_exp7a_training_mode():
    loop_core.training_mode = exp7a_model.training_mode
    base_runtime.core.training_mode = exp7a_model.training_mode
    runtime.training_mode = exp7a_model.training_mode
    aca_engine.training_mode = exp7a_model.training_mode


def execute(plan_path, expected_hash, *, resume=False):
    install_exp7a_training_mode()
    original.verify_plan = verify_plan
    original.run_path = new_run_path
    original.require_predecessor = _predecessor
    original.assert_idle_gpu = gpu_policy_mod.assert_idle_gpu
    original.initialized = exp7a_model.initialized
    original.rt = SimpleNamespace(
        **{
            **vars(runtime),
            "VerifiedDataset": exp7a_data.R2Plus1D18Preproc31Native240x320Dataset,
            "EpochStream": exp7a_data.R2Plus1D18Preproc31Native240x320EpochStream,
            "TrainingLoop": Exp7AR2Plus1D18TrainingLoop,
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
                "variant": exp7a_model.VARIANT,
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
