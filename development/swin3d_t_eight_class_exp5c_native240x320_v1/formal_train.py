"""Isolated Exp 5C launcher: native 240x320 (zero resize) + Section 3.1 + LS=0.05 on Swin3D-T 8-class.

Single-factor change vs promoted champion `swin3d_t_eight_class_preproc31_exp5a2_224_ls005_seed20261024_labelrev1_v1`
(`plan_sha256 = 1729142f1d5fed632124b168fc45dfef60b6ae45705b3724a9d47ddd7b075e0f`):
  - Input resolution kept at native 240x320 (4:3, zero resize, zero aspect-ratio distortion)
    instead of INTER_AREA full-frame resize to 224x224 (1:1).
  - All other factors (Kinetics-400 backbone, 8-class single head, head_seed=20264024, Section 3.1
    native Median+CLAHE, Temporal50 + clip_flip_color_light_v1 identical SHA256 draws,
    train LS=0.05, unsmoothed val CE selection, Adam(1e-4, wd=0), FP32, micro1/eff16/tail8,
    patience=5, seed=20261024, pre-step-1 CPU+CUDA RNG) are 100% identical to the promoted champion.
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
from development.swin3d_t_eight_class_exp5a2_224_ls005_v1 import formal_train as parent_champ
from . import augment as aug240
from . import data as exp5c_data
from . import model as exp5c_model

ROOT = labels.f.ROOT
CURRENT = labels.CURRENT
RUN = CURRENT / "swin3d_t_eight_class_preproc31_exp5c_native240x320_ls005_seed20261024_labelrev1_v1"
PARENT_CHAMP_RUN = parent_champ.RUN
PARENT_CHAMP_PLAN_SHA = "1729142f1d5fed632124b168fc45dfef60b6ae45705b3724a9d47ddd7b075e0f"
VERIFY_REPORT = CURRENT / "swin3d_t_eight_class_exp5c_native240x320_verify_20261206_v1/verify_report.json"
EXECUTION_SCHEMA = "swin3d_t_eight_class_exp5c_native240x320_ls005_formal_v1"
CANONICAL_MODE = exp5c_data.CANONICAL_MODE
TRAIN_LABEL_SMOOTHING = 0.05
VAL_LABEL_SMOOTHING = 0.0
need = original.need


def _build_preregistered_promotion() -> dict:
    champ_summary = original.read(PARENT_CHAMP_RUN / "summary.json")
    sv = champ_summary["selected_validation"]
    base_ce = float(sv["ce"])
    base_acc = float(sv["accuracy"])
    base_macro_f1 = float(sv["macro_f1"])
    return {
        "direct_baseline_run": str(PARENT_CHAMP_RUN),
        "direct_baseline_summary_sha256": original.sha(PARENT_CHAMP_RUN / "summary.json"),
        "direct_baseline_metrics_s24": {
            "val_ce": base_ce,
            "eight_class_accuracy": base_acc,
            "eight_class_macro_f1": base_macro_f1,
        },
        "epoch_selection_metric": "lowest_full_unsmoothed_eight_class_validation_ce",
        "precedence": (
            "preregistered_promotion numeric thresholds (rule_1 or rule_2 on Val CE, Macro-F1, and 8-class Accuracy "
            "vs promoted s24 Exp 5A-2A champion) exclusively govern advancement to seed20261025; "
            "mp0/mp1 zone and exact recall are mandatory diagnostic disclosures."
        ),
        "thresholds": {
            "rule_1_val_ce_lt": base_ce,
            "rule_1_macro_f1_gt": base_macro_f1,
            "rule_2_val_ce_le": round(base_ce + 0.0050, 6),
            "rule_2_macro_f1_ge": round(base_macro_f1 + 0.0100, 6),
            "rule_2_accuracy_ge": base_acc,
        },
    }


def verify_checkpoint_identity(raw_payload, plan):
    need(isinstance(raw_payload, dict), "Checkpoint payload must be a mapping")
    need(
        raw_payload.get("data_version") == plan["data_version"]
        and raw_payload.get("label_revision_sha256") == plan["label_revision_sha256"]
        and raw_payload.get("execution_schema") == EXECUTION_SCHEMA
        and raw_payload.get("spatial_policy_sha256") == aug240.POLICY_SHA
        and raw_payload.get("preprocessing_mode") == CANONICAL_MODE
        and raw_payload.get("input_resolution_hw") == [240, 320]
        and raw_payload.get("train_label_smoothing") == TRAIN_LABEL_SMOOTHING
        and raw_payload.get("val_label_smoothing") == VAL_LABEL_SMOOTHING
        and raw_payload.get("variant") == exp5c_model.VARIANT,
        "Checkpoint top-level Exp 5C identity mismatch",
    )


class Exp5CNative240x320LS005TrainingLoop(parent_champ.Exp5A2Res224LS005TrainingLoop):
    """Exact same audited TrainingLoop as promoted Exp 5A-2A champion, at native 240x320."""

    def __init__(self, model, plan, fetch, checkpoint, run_id, *, publish=None):
        labels.require_revision_identity(plan)
        preproc_data.require_preproc_identity(plan, expected_mode=CANONICAL_MODE)
        need(
            plan.get("execution_schema") == EXECUTION_SCHEMA
            and plan.get("variant") == exp5c_model.VARIANT
            and plan.get("train_label_smoothing") == TRAIN_LABEL_SMOOTHING
            and plan.get("val_label_smoothing") == VAL_LABEL_SMOOTHING
            and plan.get("normalization_policy") == exp5c_model.NORM_POLICY
            and plan.get("temporal_sampling") == sampling.POLICY
            and plan.get("spatial_augmentation") == aug240.POLICY
            and plan.get("input_resolution_hw") == [240, 320],
            "Only Exp 5C native 240x320 LS=0.05 plans accepted",
        )
        exp5c_model.validate_architecture(model)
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
                    batch.get("spatial_policy_sha256") == aug240.POLICY_SHA,
                    "Missing native 240x320 train spatial policy SHA",
                )
            else:
                need("spatial_policy_sha256" not in batch, "Validation must not carry spatial aug policy")
            return batch

        need(
            plan.get("test_enabled") is False
            and plan["seed"] == exp5c_model.SEED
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
        exp5c_model.training_mode(model)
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
            exp5c_model.training_mode(self.model)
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
                    (parent_champ.summed_ce_label_smoothed(logits, y, eps=eps) / len(indices)).backward()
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
        payload["variant"] = exp5c_model.VARIANT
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
        return runtime.TrainingLoop.resume(self)


def _base_plan():
    champ_disk = original.read(PARENT_CHAMP_RUN / "plan.json")
    champ_sha = original.core.plan_digest(champ_disk)
    need(champ_sha == PARENT_CHAMP_PLAN_SHA, "Parent Exp 5A-2A champion plan SHA mismatch")
    original.completed_result(PARENT_CHAMP_RUN, champ_disk)

    cur_runtime = {**baseline_formal.runtime_identity(), "torchvision": torchvision.__version__}
    need(cur_runtime == champ_disk["runtime"], "Runtime drifted vs parent Exp 5A-2A champion")

    plan = deepcopy(champ_disk)
    plan.pop("exp5a2_verify_acceptance", None)
    plan["preregistered_promotion"] = _build_preregistered_promotion()
    plan.update(
        execution_schema=EXECUTION_SCHEMA,
        variant=exp5c_model.VARIANT,
        input_resolution_hw=[240, 320],
        spatial_augmentation=aug240.POLICY,
        spatial_policy_sha256=aug240.POLICY_SHA,
        purpose="exp5c_single_factor_native_240x320_zero_resize_on_promoted_ls005_section31_eight_class_baseline",
        model_display_name="Swin3D-T 八類＋3.1＋LS 0.05（Exp 5C：原生 240×320 零縮放 4:3）",
        parent_promoted_champion_run=str(PARENT_CHAMP_RUN),
        parent_promoted_champion_plan_sha256=champ_sha,
        train_label_smoothing=TRAIN_LABEL_SMOOTHING,
        val_label_smoothing=VAL_LABEL_SMOOTHING,
        allowed_run_directory=str(RUN),
        gpu_policy=gpu_policy_mod.make_gpu_policy(),
        automatic_next_arm=False,
        automatic_restart=False,
        test_records_included=False,
    )
    hashes = deepcopy(champ_disk["code_sha256"])
    for p in sorted((ROOT / "development/swin3d_t_eight_class_exp5c_native240x320_v1").glob("*.py")):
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
            rep.get("status") == "PASS_EXP5C_VERIFY"
            and rep.get("variant") == exp5c_model.VARIANT
            and rep.get("input_resolution_hw") == [240, 320]
            and rep.get("train_label_smoothing") == TRAIN_LABEL_SMOOTHING
            and rep.get("val_label_smoothing") == VAL_LABEL_SMOOTHING
            and rep.get("ls_formula_parity_passed") is True
            and rep.get("val_strictly_unsmoothed_passed") is True
            and rep.get("all_12_blocks_full_8x7x7_no_clipping") is True
            and rep.get("real_clip_decode_and_draw_parity_passed") is True
            and rep.get("gpu_deterministic_ls_step_passed") is True
            and rep.get("head_weight_matches_s24_champion") is True
            and rep.get("cpu_rng_parity_vs_champion_passed") is True
            and rep.get("cuda_rng_parity_vs_champion_passed") is True
            and rep.get("test_rejection_passed") is True
            and rep.get("test_video_opens") == 0,
            "Missing or mismatched Exp 5C verify report",
        )
        plan["exp5c_verify_acceptance"] = {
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
        "Exp 5C plan identity mismatch",
    )
    need(plan == build_plan(require_verify=True), "Code, runtime, or plan changed")


def new_run_path(variant):
    need(variant == exp5c_model.VARIANT, f"Unexpected variant: {variant}")
    return RUN


def _predecessor(plan):
    labels.require_revision_identity(plan)
    preproc_data.require_preproc_identity(plan, expected_mode=CANONICAL_MODE)
    parent = original.read(PARENT_CHAMP_RUN / "plan.json")
    need(
        original.core.plan_digest(parent) == plan["parent_promoted_champion_plan_sha256"],
        "Parent Exp 5A-2A champion plan mismatch",
    )
    original.completed_result(PARENT_CHAMP_RUN, parent)


def install_exp5c_training_mode():
    loop_core.training_mode = exp5c_model.training_mode
    base_runtime.core.training_mode = exp5c_model.training_mode
    runtime.training_mode = exp5c_model.training_mode
    aca_engine.training_mode = exp5c_model.training_mode


def execute(plan_path, expected_hash, *, resume=False):
    install_exp5c_training_mode()
    original.verify_plan = verify_plan
    original.run_path = new_run_path
    original.require_predecessor = _predecessor
    original.assert_idle_gpu = gpu_policy_mod.assert_idle_gpu
    original.initialized = exp5c_model.initialized
    original.rt = SimpleNamespace(
        **{
            **vars(runtime),
            "VerifiedDataset": exp5c_data.SwinEightClassPreproc31Native240x320Dataset,
            "EpochStream": exp5c_data.SwinEightClassPreproc31Native240x320EpochStream,
            "TrainingLoop": Exp5CNative240x320LS005TrainingLoop,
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
                "variant": exp5c_model.VARIANT,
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
