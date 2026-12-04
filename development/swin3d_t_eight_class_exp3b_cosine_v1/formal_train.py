"""Isolated Exp 3B launcher: `--arm adam_cosine` (Rung 1) and `--arm adamw_cosine` (Rung 2).

Direct comparison ladder on promoted s24 3.1 single-head champion
(`swin3d_t_eight_class_preproc31_spatial_seed20261024_labelrev1_v1`,
`plan_sha256 = 679e0a16148674634ec634b150d0d7ee416a4bf3959385920b72a40dbec726c0`):
  - Rung 0 (champion): Adam(lr=1e-4 const, wd=0)
  - Rung 1 (`adam_cosine`):  Adam(lr=1e-4 -> 1e-6 step-cosine over 12 epochs / 5,400 updates, clamped at 1e-6, wd=0)
  - Rung 2 (`adamw_cosine`): AdamW(lr=1e-4 -> 1e-6 same cosine, wd=1e-2 on decay group, wd=0.0 on LN/bias/pos_bias)
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import math
from pathlib import Path
from types import SimpleNamespace

import torch
from torch import nn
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
from development.swin3d_t_eight_class_v1 import model as swin_model

ROOT = labels.f.ROOT
CURRENT = labels.CURRENT
PARENT_P31_RUN = parent_p31.RUN
PARENT_P31_PLAN_SHA = "679e0a16148674634ec634b150d0d7ee416a4bf3959385920b72a40dbec726c0"
VERIFY_REPORT = CURRENT / "swin3d_t_eight_class_exp3b_cosine_verify_20261204_v1/verify_report.json"
CANONICAL_MODE = p31_data.CANONICAL_MODE
need = original.need

LR_MAX = 1e-4
LR_MIN = 1e-6
UPDATES_PER_EPOCH = 450  # ceil(7192 / 16) = 450
COSINE_T_MAX_EPOCHS = 12
COSINE_T_MAX_UPDATES = COSINE_T_MAX_EPOCHS * UPDATES_PER_EPOCH  # 5400
ADAMW_WEIGHT_DECAY = 1e-2

COSINE_SCHEDULE_SPEC = {
    "type": "step_level_cosine_clamped",
    "lr_max": LR_MAX,
    "lr_min": LR_MIN,
    "t_max_epochs": COSINE_T_MAX_EPOCHS,
    "t_max_updates": COSINE_T_MAX_UPDATES,
    "updates_per_epoch": UPDATES_PER_EPOCH,
    "post_t_max_policy": "clamped_at_lr_min",
}

EXP3B_PREREGISTERED_PROMOTION = {
    "direct_baseline_run": str(PARENT_P31_RUN),
    "direct_baseline_metrics_s24": {
        "val_ce": 0.8030213375510755,
        "eight_class_accuracy": 0.7149321266968326,
        "eight_class_macro_f1": 0.6064011044314006,
    },
    "epoch_selection_metric": "lowest_full_eight_class_validation_ce",
    "advance_to_seed20261025_if_either": {
        "rule_1_clear_win": "val_ce < 0.8030213375510755 AND eight_class_macro_f1 > 0.6064011044314006",
        "rule_2_comparable_ce_macro_f1_win": (
            "val_ce <= 0.8080 (within +0.0050 tolerance) "
            "AND eight_class_macro_f1 >= 0.6164 (>= +0.0100) "
            "AND eight_class_accuracy >= 0.7149321266968326"
        ),
    },
}

ARM_CONFIG = {
    "adam_cosine": {
        "execution_schema": "swin3d_t_eight_class_exp3b_adam_cosine_formal_v1",
        "run_dir": CURRENT / "swin3d_t_eight_class_preproc31_exp3b_adam_cosine_seed20261024_labelrev1_v1",
        "display_name": "Swin3D-T 八類＋3.1（Exp 3B-1：純單因子 Adam ＋ Cosine LR）",
        "purpose": "exp3b_rung1_single_factor_adam_plus_step_cosine_lr_on_s24_3_1_baseline",
        "optimizer_type": "Adam",
        "weight_decay": 0.0,
        "use_no_decay_groups": False,
    },
    "adamw_cosine": {
        "execution_schema": "swin3d_t_eight_class_exp3b_adamw_cosine_formal_v1",
        "run_dir": CURRENT / "swin3d_t_eight_class_preproc31_exp3b_adamw_cosine_seed20261024_labelrev1_v1",
        "display_name": "Swin3D-T 八類＋3.1（Exp 3B-2：AdamW no_decay ＋ Cosine LR）",
        "purpose": "exp3b_rung2_adamw_wd1e2_nodecay_plus_step_cosine_lr_on_s24_3_1_baseline",
        "optimizer_type": "AdamW",
        "weight_decay": ADAMW_WEIGHT_DECAY,
        "use_no_decay_groups": True,
    },
}


def cosine_lr_for_update(update_index: int) -> float:
    """Deterministic step-level cosine LR clamped at LR_MIN once update_index >= COSINE_T_MAX_UPDATES."""
    u = min(max(int(update_index), 0), COSINE_T_MAX_UPDATES)
    return LR_MIN + 0.5 * (LR_MAX - LR_MIN) * (1.0 + math.cos(math.pi * u / COSINE_T_MAX_UPDATES))


def split_adamw_param_groups(model: nn.Module) -> tuple[list[dict], dict]:
    """Split trainable params into decay (wd=1e-2) vs no_decay (wd=0.0: LN, bias, relative_position_bias_table)."""
    ln_param_ids = set()
    for m in model.modules():
        if isinstance(m, nn.LayerNorm):
            for p in m.parameters(recurse=False):
                ln_param_ids.add(id(p))

    decay_params, no_decay_params = [], []
    decay_names, no_decay_names = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        is_no_decay = (
            id(p) in ln_param_ids
            or name.endswith(".bias")
            or p.ndim <= 1
            or "relative_position_bias_table" in name
        )
        if is_no_decay:
            no_decay_params.append(p)
            no_decay_names.append(name)
        else:
            decay_params.append(p)
            decay_names.append(name)

    need(set(decay_names).isdisjoint(set(no_decay_names)), "Overlap between decay and no_decay params")
    total_count = sum(p.numel() for p in decay_params) + sum(p.numel() for p in no_decay_params)
    need(total_count == swin_model.EXPECTED_TOTAL_PARAMS, f"Param split count mismatch: {total_count}")
    groups = [
        {"params": decay_params, "weight_decay": ADAMW_WEIGHT_DECAY, "group_name": "decay"},
        {"params": no_decay_params, "weight_decay": 0.0, "group_name": "no_decay"},
    ]
    summary = {
        "decay_tensor_count": len(decay_names),
        "decay_param_count": sum(p.numel() for p in decay_params),
        "no_decay_tensor_count": len(no_decay_names),
        "no_decay_param_count": sum(p.numel() for p in no_decay_params),
        "no_decay_includes": ["LayerNorm", "bias", "ndim<=1", "relative_position_bias_table"],
    }
    return groups, summary


def make_training_loop_cls(arm: str):
    cfg = ARM_CONFIG[arm]
    schema = cfg["execution_schema"]

    class _Exp3BCosineTrainingLoop(runtime.TrainingLoop):
        def __init__(self, model, plan, fetch, checkpoint, run_id, *, publish=None):
            labels.require_revision_identity(plan)
            preproc_data.require_preproc_identity(plan, expected_mode=CANONICAL_MODE)
            need(
                plan.get("execution_schema") == schema
                and plan.get("arm") == arm
                and plan.get("variant") == swin_model.VARIANT
                and plan.get("cosine_schedule") == COSINE_SCHEDULE_SPEC
                and plan.get("normalization_policy") == swin_model.NORM_POLICY
                and plan.get("temporal_sampling") == sampling.POLICY
                and plan.get("spatial_augmentation") == augment.POLICY,
                f"Only Exp 3B ({arm}) plans accepted",
            )
            swin_model.validate_architecture(model)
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
                and plan["seed"] == swin_model.SEED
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
            swin_model.training_mode(model)
            if cfg["use_no_decay_groups"]:
                groups, _ = split_adamw_param_groups(model)
                self.optimizer = torch.optim.AdamW(
                    groups,
                    lr=LR_MAX,
                    betas=(0.9, 0.999),
                    eps=1e-8,
                    amsgrad=False,
                    foreach=False,
                    fused=False,
                )
            else:
                self.optimizer = torch.optim.Adam(
                    [p for p in model.parameters() if p.requires_grad],
                    lr=LR_MAX,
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

        def _set_lr_for_current_update(self) -> float:
            lr = cosine_lr_for_update(self.state["updates"])
            for g in self.optimizer.param_groups:
                g["lr"] = lr
            return lr

        def _run(self, stop):
            n, b = len(self.plan["train_ids"]), self.plan["effective"]
            while self.state["epoch"] < self.plan["max_epochs"] and self.state["bad_epochs"] < self.plan["patience"]:
                swin_model.training_mode(self.model)
                order = torch.randperm(
                    n, generator=torch.Generator().manual_seed(self.plan["seed"] + self.state["epoch"])
                ).tolist()
                metric = loop_core.restore_metrics(self.state["train_metrics"])
                epoch_lr_start = cosine_lr_for_update(self.state["updates"])
                epoch_lr_last = epoch_lr_start
                while self.state["cursor"] < n:
                    if stop("train", deepcopy(self.state), self.state["cursor"]):
                        self._save()
                        return "paused"
                    start = self.state["cursor"]
                    indices = order[start : start + b]
                    epoch_lr_last = self._set_lr_for_current_update()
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
                candidate["history"].append(
                    {
                        "epoch": candidate["epoch"],
                        "lr_epoch_start": epoch_lr_start,
                        "lr_epoch_last": epoch_lr_last,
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
            payload["execution_schema"] = schema
            payload["arm"] = arm
            payload["optimizer_type"] = cfg["optimizer_type"]
            payload["cosine_schedule"] = COSINE_SCHEDULE_SPEC
            payload["data_version"] = self.plan["data_version"]
            payload["label_revision_sha256"] = self.plan["label_revision_sha256"]
            payload["spatial_policy_sha256"] = self.plan["spatial_policy_sha256"]
            payload["normalization_policy"] = self.plan["normalization_policy"]
            payload["preprocessing_version"] = self.plan["preprocessing_version"]
            payload["preprocessing_policy_sha256"] = self.plan["preprocessing_policy_sha256"]
            payload["preprocessing_mode"] = self.plan["preprocessing_mode"]
            return payload

        def resume(self):
            need(not self.started, "Resume before run only")
            labels.require_revision_identity(self.plan)
            preproc_data.require_preproc_identity(self.plan, expected_mode=CANONICAL_MODE)
            payload = torch.load(self.checkpoint, map_location="cpu", weights_only=True)
            need(
                payload.get("execution_schema") == schema
                and payload.get("arm") == arm
                and payload["run_id"] == self.run_id
                and payload["plan"] == self.plan
                and payload["plan_sha256"] == loop_core.plan_digest(self.plan),
                "Resume identity mismatch",
            )
            loop_core.finite_tree(payload)
            base_runtime.validate_state(payload["state"], self.plan, payload["best_model"])
            self.model.load_state_dict(payload["model"], strict=True)
            self.optimizer.load_state_dict(payload["optimizer"])
            self.state = deepcopy(payload["state"])
            self.committed = deepcopy(self.state)
            self.best_model = base_runtime.cpu_tree(payload["best_model"])
            self.optimizer.zero_grad(set_to_none=True)
            loop_core.restore_rng(payload["rng"])
            if self.device.type == "cuda":
                torch.cuda.set_rng_state_all(payload["cuda_rng"])
            self._set_lr_for_current_update()
            self.started = True
            if self.publish:
                self.publish("restored_from_checkpoint", self.committed)

    return _Exp3BCosineTrainingLoop


def _base_plan(arm: str):
    need(arm in ARM_CONFIG, f"Unknown arm: {arm}")
    cfg = ARM_CONFIG[arm]
    parent_disk = original.read(PARENT_P31_RUN / "plan.json")
    parent_sha = original.core.plan_digest(parent_disk)
    need(parent_sha == PARENT_P31_PLAN_SHA, "Parent s24 3.1 baseline plan SHA mismatch")
    original.completed_result(PARENT_P31_RUN, parent_disk)

    cur_runtime = {**baseline_formal.runtime_identity(), "torchvision": torchvision.__version__}
    need(cur_runtime == parent_disk["runtime"], "Runtime drifted vs parent s24 3.1 baseline")

    plan = deepcopy(parent_disk)
    plan.update(
        execution_schema=cfg["execution_schema"],
        arm=arm,
        purpose=cfg["purpose"],
        model_display_name=cfg["display_name"],
        parent_s24_3_1_baseline_run=str(PARENT_P31_RUN),
        parent_s24_3_1_baseline_plan_sha256=parent_sha,
        optimizer_spec={
            "type": cfg["optimizer_type"],
            "lr_max": LR_MAX,
            "lr_min": LR_MIN,
            "weight_decay": cfg["weight_decay"],
            "use_no_decay_groups": cfg["use_no_decay_groups"],
            "betas": [0.9, 0.999],
            "eps": 1e-8,
        },
        cosine_schedule=COSINE_SCHEDULE_SPEC,
        preregistered_promotion=EXP3B_PREREGISTERED_PROMOTION,
        allowed_run_directory=str(cfg["run_dir"]),
        gpu_policy=gpu_policy_mod.make_gpu_policy(),
        automatic_next_arm=False,
        automatic_restart=False,
        test_records_included=False,
    )
    hashes = deepcopy(parent_disk["code_sha256"])
    for p in sorted((ROOT / "development/swin3d_t_eight_class_exp3b_cosine_v1").glob("*.py")):
        hashes[str(p.relative_to(ROOT))] = original.sha(p)
    plan["code_sha256"] = dict(sorted(hashes.items()))
    labels.require_revision_identity(plan)
    preproc_data.require_preproc_identity(plan, expected_mode=CANONICAL_MODE)
    return plan


def build_plan(arm: str, *, require_verify=True):
    plan = _base_plan(arm)
    if require_verify:
        rep = original.read(VERIFY_REPORT)
        need(
            rep.get("status") == "PASS_EXP3B_VERIFY"
            and rep.get("cosine_endpoints_passed") is True
            and rep.get("adamw_no_decay_split_passed") is True
            and rep.get("head_weight_matches_s24_3_1_baseline") is True
            and rep.get("cpu_rng_parity_vs_baseline_passed") is True
            and rep.get("cuda_rng_parity_vs_baseline_passed") is True
            and rep.get("test_rejection_passed") is True
            and rep.get("test_video_opens") == 0,
            "Missing or mismatched Exp 3B verify report",
        )
        plan["exp3b_verify_acceptance"] = {
            "path": str(VERIFY_REPORT),
            "sha256": original.sha(VERIFY_REPORT),
        }
    return plan


def install_swin_training_mode():
    loop_core.training_mode = swin_model.training_mode
    base_runtime.core.training_mode = swin_model.training_mode
    runtime.training_mode = swin_model.training_mode
    aca_engine.training_mode = swin_model.training_mode


def execute(arm: str, plan_path: Path, expected_hash: str, *, resume=False):
    cfg = ARM_CONFIG[arm]
    run_dir = cfg["run_dir"]

    def _verify_plan(plan, digest):
        labels.require_revision_identity(plan)
        preproc_data.require_preproc_identity(plan, expected_mode=CANONICAL_MODE)
        need(
            plan.get("execution_schema") == cfg["execution_schema"]
            and plan.get("arm") == arm
            and original.core.plan_digest(plan) == digest,
            f"Exp 3B ({arm}) plan identity mismatch",
        )
        need(plan == build_plan(arm, require_verify=True), "Code, runtime, or plan changed")

    def _run_path(variant):
        need(variant == swin_model.VARIANT, f"Unexpected variant: {variant}")
        return run_dir

    def _predecessor(plan):
        labels.require_revision_identity(plan)
        preproc_data.require_preproc_identity(plan, expected_mode=CANONICAL_MODE)
        parent_plan = original.read(PARENT_P31_RUN / "plan.json")
        need(
            original.core.plan_digest(parent_plan) == plan["parent_s24_3_1_baseline_plan_sha256"],
            "Parent s24 3.1 baseline plan mismatch",
        )
        original.completed_result(PARENT_P31_RUN, parent_plan)

    install_swin_training_mode()
    original.verify_plan = _verify_plan
    original.run_path = _run_path
    original.require_predecessor = _predecessor
    original.assert_idle_gpu = gpu_policy_mod.assert_idle_gpu
    original.initialized = swin_model.initialized
    original.rt = SimpleNamespace(
        **{
            **vars(runtime),
            "VerifiedDataset": p31_data.SwinEightClassPreproc31Dataset,
            "EpochStream": p31_data.SwinEightClassPreproc31EpochStream,
            "TrainingLoop": make_training_loop_cls(arm),
        }
    )
    return original.execute(plan_path, expected_hash, run_dir, resume=resume)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    prepare = sub.add_parser("prepare")
    prepare.add_argument("--arm", choices=sorted(ARM_CONFIG), required=True)
    prepare.add_argument("--output", type=Path, required=True)
    for command in ("start", "resume"):
        p = sub.add_parser(command)
        p.add_argument("--arm", choices=sorted(ARM_CONFIG), required=True)
        p.add_argument("--plan", type=Path, required=True)
        p.add_argument("--plan-sha256", required=True)
    args = parser.parse_args()
    if args.command == "prepare":
        plan = build_plan(args.arm, require_verify=True)
        observed = gpu_policy_mod.assert_idle_gpu(plan["gpu_policy"])
        path = original.safe_new_directory(args.output)
        runtime.atomic_json(path / "plan.json", plan)
        runtime.atomic_json(
            path / "review.json",
            {
                "status": "prepared_not_started",
                "at_taiwan": runtime.now(),
                "arm": args.arm,
                "plan_sha256": original.core.plan_digest(plan),
                "optimizer_spec": plan["optimizer_spec"],
                "cosine_schedule": plan["cosine_schedule"],
                "gpu_processes": observed,
                "run_directory": str(ARM_CONFIG[args.arm]["run_dir"]),
                "model_instances": 0,
                "video_decodes": 0,
                "optimizer_updates": 0,
                "test_video_opens": 0,
                "automatic_restart": False,
            },
        )
        print(original.core.plan_digest(plan), flush=True)
    else:
        execute(args.arm, args.plan, args.plan_sha256, resume=(args.command == "resume"))


if __name__ == "__main__":
    main()
