"""Bounded 5/8 GPU Readiness for ACA 8-class + Section 3.1 CLAHE-only ablation.

Atomic persistent optimizer-update ledger:
  - Planned updates: 5 (Run A: 3 [Ep1: 16+tail8, Ep2: 16]; Run B resumed from
    non-empty best_model: 2 [Ep2: 16 compared 6/6 vs Run A + tail8])
  - Hard cap across retries: 8 updates

Uses ONLY:
  - First 24 clips from fixed 32 train clips (real MP4 decode + real clahe_only
    on-the-fly via ClaheOnlyEpochStream(workers=2, spawn, prefetch=2))
  - 4 synthetic 320x240 BGR validation clips (0 real validation/test opens)
  - Tracks BOTH Run A peak VRAM and overall readiness peak VRAM explicitly.
  - Deletes all temporary checkpoints; formal run directory untouched.
"""
import copy
import gc
import hashlib
import json
import os
import shutil
import time
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import torch
from torch import nn

from development.aca_eight_class_data_v1 import formal_train as baseline_formal
from development.aca_eight_class_data_v1 import loop_core as core
from development.aca_eight_class_data_v1.gpu_readiness import configure, equal as tree_equal
from development.aca_net_v1.modules import TSCI
from development.aca_reconstruction_v2 import engine as eng
from development.aca_reconstruction_v2 import training_runtime as rt
from development.aca_reconstruction_v2.model import initialized
from development.aca_spatial_pair_v1 import formal_train as gpu_policy_mod
from development.adjudicated_input_v1 import adapter as labels
from . import cli
from . import data as pd
from . import preproc

ROOT = Path(__file__).resolve().parents[2]
SOURCE_ROOT = Path("/home/tsai/projects/basketball")
CURRENT = SOURCE_ROOT / "outputs/01_current"
DIAG32 = CURRENT / "input_diagnostic32_20261119_v1"
OUT_DIR = CURRENT / "aca_preproc_clahe_only_eight_class_readiness_20261130_v1"
PLANNED_UPDATES = 5
MAX_UPDATES_HARD_CAP = 8
need = core.need


class _SyntheticVideoCapture:
    def __init__(self, frames_bgr, fps=25.0):
        self._frames = frames_bgr
        self._fps = float(fps)
        self._idx = 0

    def isOpened(self):
        return True

    def get(self, prop_id):
        if prop_id == cv2.CAP_PROP_FRAME_COUNT:
            return float(len(self._frames))
        if prop_id == cv2.CAP_PROP_FPS:
            return self._fps
        return 0.0

    def read(self):
        if self._idx < len(self._frames):
            f = self._frames[self._idx]
            self._idx += 1
            return True, f.copy()
        return False, None

    def release(self):
        return None


def _fake_open_guarded(_size_bytes):
    r_fd, w_fd = os.pipe()
    os.close(w_fd)
    return r_fd


def state_dict_sha(sd):
    h = hashlib.sha256()
    for k in sorted(sd.keys()):
        v = sd[k].detach().cpu().contiguous().numpy()
        h.update(k.encode("utf-8"))
        h.update(str(v.dtype).encode("utf-8"))
        h.update(str(v.shape).encode("utf-8"))
        h.update(v.tobytes())
    return h.hexdigest()


class AtomicGpuLedger:
    def __init__(self, path: Path, planned=PLANNED_UPDATES, hard_cap=MAX_UPDATES_HARD_CAP):
        self.path = Path(path)
        self.planned = planned
        self.hard_cap = hard_cap
        if self.path.exists():
            self.data = json.loads(self.path.read_text(encoding="utf-8"))
        else:
            self.data = {
                "planned_updates": planned,
                "hard_cap_updates": hard_cap,
                "updates_committed": 0,
                "events": [],
            }
            self._flush()
        need(self.data["updates_committed"] <= hard_cap, "GPU update ledger already exceeded hard cap")

    def _flush(self):
        rt.atomic_json(self.path, self.data)

    def reserve_and_commit(self, tag):
        need(self.data["updates_committed"] < self.hard_cap,
             f"GPU hard cap ({self.hard_cap}) reached; refusing step {tag}")
        self.data["updates_committed"] += 1
        self.data["events"].append({
            "step_global": self.data["updates_committed"],
            "tag": tag,
            "at_taiwan": rt.now(),
        })
        self._flush()
        return self.data["updates_committed"]


def _bn_groups(model):
    tsci_bn_ids = {
        id(g.bn)
        for m in model.modules()
        if isinstance(m, TSCI)
        for g in (m.channel, m.height, m.width)
    }
    backbone_bn, tsci_bn = [], []
    for name, m in model.named_modules():
        if isinstance(m, nn.modules.batchnorm._BatchNorm):
            (tsci_bn if id(m) in tsci_bn_ids else backbone_bn).append((name, m))
    return backbone_bn, tsci_bn


def _snapshot_bn(bn_list):
    return {
        name: {
            "running_mean": m.running_mean.detach().cpu().clone(),
            "running_var": m.running_var.detach().cpu().clone(),
            "num_batches_tracked": m.num_batches_tracked.detach().cpu().clone(),
            "momentum": m.momentum,
        }
        for name, m in bn_list
    }


class SyntheticValClaheOnlyDataset:
    def __init__(self, video_ids, revision, seed=2026113003):
        self.video_ids = list(video_ids)
        self.revision = revision
        self._base_ds = pd.ClaheOnlyDataset(
            source_root=SOURCE_ROOT, split="validation", mode=cli.CANONICAL_MODE, video_ids=self.video_ids
        )
        g = np.random.default_rng(seed)
        self._clips = []
        for idx in range(len(self.video_ids)):
            base = g.integers(15, 240, (240, 320, 3), dtype=np.uint8)
            frames = np.stack([
                np.clip(base.astype(np.int16) + (((t + idx * 5) * 3) % 21 - 10), 0, 255).astype(np.uint8)
                for t in range(60)
            ])
            self._clips.append(frames)

    def __len__(self):
        return len(self.video_ids)

    def __getitem__(self, index):
        vid = self.video_ids[index]
        ref = self.revision.record(vid, "validation")
        frames = self._clips[index]
        fake_stat = os.stat_result((0o100644, 1, 1, 1, 0, 0, ref["source_size_bytes"], 0, 0, 0))
        with patch.object(pd.baseline, "guarded_source_sha256", return_value=ref["source_sha256"]), \
             patch.object(pd.gate1a, "open_guarded", side_effect=lambda _p: _fake_open_guarded(ref["source_size_bytes"])), \
             patch.object(os, "fstat", return_value=fake_stat), \
             patch.object(cv2, "VideoCapture", side_effect=lambda _p, _b=None: _SyntheticVideoCapture(frames)):
            return self._base_ds[index]


class BoundedClaheOnlyEngLoop(eng.EngineeringLoop):
    def __init__(self, model, plan, fetch, checkpoint, run_id, ledger: AtomicGpuLedger, tag_prefix, *, publish=None):
        labels.require_revision_identity(plan)
        pd.require_clahe_only_identity(plan, expected_mode=cli.CANONICAL_MODE)
        revision = labels.LabelRevision()
        self.fetch_wait_sec = {"train": [], "validation": []}

        def guarded_fetch(split, index):
            t0 = time.perf_counter()
            batch = fetch(split, index)
            self.fetch_wait_sec[split].append(time.perf_counter() - t0)
            labels.require_revision_identity(batch)
            pd.require_clahe_only_identity(batch, expected_mode=cli.CANONICAL_MODE)
            need(batch["label_revision_sha256"] == plan["label_revision_sha256"], "Revision mismatch")
            need(batch["preprocessing_policy_sha256"] == plan["preprocessing_policy_sha256"], "Policy mismatch")
            vid = plan[split + "_ids"][index]
            ref = revision.record(vid, split)
            need(
                batch["targets"].tolist() == [ref["class_id"]]
                and batch["binary_targets"].tolist() == [ref["binary_label"]]
                and batch["records"][0]["video_id"] == vid
                and batch["records"][0]["original_class"] == ref["original_class"]
                and batch["records"][0]["effective_class"] == ref["effective_class"]
                and batch["records"][0]["metadata"]["preprocessing"]["median_enabled"] is False,
                "Target/provenance/CLAHE-only metadata mismatch",
            )
            return batch

        super().__init__(model, plan, guarded_fetch, checkpoint, run_id, publish=publish)
        self._ledger = ledger
        self._tag_prefix = tag_prefix
        orig_step = self.optimizer.step

        def guarded_step(*args, **kwargs):
            self._ledger.reserve_and_commit(f"{self._tag_prefix}_upd{self.state['updates'] + 1}")
            return orig_step(*args, **kwargs)

        self.optimizer.step = guarded_step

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
        pd.require_clahe_only_identity(self.plan, expected_mode=cli.CANONICAL_MODE)
        raw = torch.load(self.checkpoint, map_location="cpu", weights_only=True)
        pd.verify_checkpoint_identity(raw, self.plan, expected_mode=cli.CANONICAL_MODE)
        return super().resume()


def run_readiness(out_dir: Path):
    t_all = time.monotonic()
    need(os.environ.get("CUBLAS_WORKSPACE_CONFIG") == ":4096:8",
         "Set CUBLAS_WORKSPACE_CONFIG=:4096:8 before starting Python")
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = out_dir / "_tmp_ckpts"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    policy = gpu_policy_mod.make_gpu_policy()
    observed_gpu_procs = gpu_policy_mod.assert_idle_gpu(policy)
    configure()
    need(torch.cuda.is_available(), "CUDA required")
    need(not torch.backends.cuda.matmul.allow_tf32 and not torch.backends.cudnn.allow_tf32, "TF32 must be off")
    need(torch.are_deterministic_algorithms_enabled(), "Deterministic algorithms must be on")
    cv2.setNumThreads(1)
    torch.set_num_threads(4)

    cur_runtime = baseline_formal.runtime_identity()
    hist_plan = json.loads(cli.HISTORICAL_CONTROL_PLAN.read_text(encoding="utf-8"))
    hist_runtime = hist_plan["runtime"]
    runtime_diff = {
        k: {"historical": hist_runtime.get(k), "current": cur_runtime.get(k), "match": hist_runtime.get(k) == cur_runtime.get(k)}
        for k in sorted(set(hist_runtime) | set(cur_runtime))
    }

    cpu_rep = json.loads(cli.CPU_ACCEPTANCE_REPORT.read_text(encoding="utf-8"))
    need(cpu_rep["status"] == "PASS_CLAHE_ONLY_CPU" and cpu_rep["policy_sha256"] == preproc.POLICY_SHA,
         "CPU acceptance prerequisite missing")
    need(not cli.RUN.exists(), f"Formal run directory must not exist yet: {cli.RUN}")

    ledger = AtomicGpuLedger(out_dir / "gpu_ledger.json")
    need(ledger.data["updates_committed"] == 0, "Expected clean 0-update start")

    m_c1, init_ev = initialized("aca")
    m_c2, init_ev2 = initialized("aca")
    need(init_ev == init_ev2, "Init provenance mismatch")
    init_sha1 = state_dict_sha(m_c1.state_dict())
    need(init_sha1 == state_dict_sha(m_c2.state_dict()), "Fresh init non-deterministic")
    bb_bn, tsci_bn = _bn_groups(m_c1)
    tsci_momentums = sorted({float(m.momentum) for _, m in tsci_bn})
    need(len(bb_bn) > 0 and len(tsci_bn) == 48 and tsci_momentums == [0.1],
         f"Expected 48 TSCI BN at momentum=0.1, got {len(tsci_bn)} / {tsci_momentums}")
    del m_c1, m_c2
    gc.collect()

    rev = labels.LabelRevision()
    train_ids_24 = [
        json.loads((DIAG32 / f"{i:02d}" / "evidence.json").read_text(encoding="utf-8"))["video_id"]
        for i in range(1, 25)
    ]
    val_ids_4 = list(hist_plan["validation_ids"][:4])
    eng_plan = {
        "schema": eng.SCHEMA,
        "formal_training_authorized": False,
        "test_enabled": False,
        "variant": "aca",
        "seed": 20261024,
        "max_epochs": 2,
        "patience": 5,
        "effective": 16,
        "checkpoint_every": 25,
        "train_ids": train_ids_24,
        "validation_ids": val_ids_4,
        "data_version": labels.VERSION,
        "label_revision_sha256": labels.MANIFEST_SHA,
        "label_patch_sha256": labels.PATCH_SHA,
        "pixel_contract_parent_sha256": labels.f.CONTRACT_SHA256,
        "preprocessing_version": preproc.VERSION,
        "preprocessing_policy_sha256": preproc.POLICY_SHA,
        "preprocessing_mode": cli.CANONICAL_MODE,
        "input_contract_sha256": None,
        "fixed_uniform_tensor_match_claimed": False,
    }

    ds_train = cli.ClaheOnlyFormalDataset(SOURCE_ROOT, "train", train_ids_24, rev._manifest["reference"])
    ds_val_synth = SyntheticValClaheOnlyDataset(val_ids_4, rev)
    datasets = {"train": ds_train, "validation": ds_val_synth}

    # RUN A (3 updates: Ep1 [16 + tail 8] + Ep1 val [non-empty best_model] + Ep2 [16])
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    model_a, _ = initialized("aca")
    model_a = model_a.to("cuda")
    bb_a, tsci_a = _bn_groups(model_a)
    bb_init_snap = _snapshot_bn(bb_a)
    tsci_init_snap = _snapshot_bn(tsci_a)
    bn_before_val, bn_after_val = {}, {}

    ckpt_a = tmp_dir / "run_a.pt"
    ckpt_ep1_copy = tmp_dir / "epoch1_resume_ckpt.pt"
    loop_a_holder = {}
    stream_a = cli.ClaheOnlyEpochStream(datasets, eng_plan, lambda: loop_a_holder["loop"].state, workers=2)

    def on_pub_a(event, state):
        if event == "checkpoint_committed" and state["epoch"] == 1 and state["cursor"] == 0:
            bn_after_val["bb"] = _snapshot_bn(bb_a)
            bn_after_val["tsci"] = _snapshot_bn(tsci_a)
            shutil.copy2(ckpt_a, ckpt_ep1_copy)

    loop_a = BoundedClaheOnlyEngLoop(
        model_a, eng_plan, stream_a, ckpt_a, "clahe_rd_a", ledger, "runA", publish=on_pub_a
    )
    loop_a_holder["loop"] = loop_a

    def stop_a(phase, state, seen):
        if phase == "validation" and seen == 0 and state["epoch"] == 0:
            bn_before_val["bb"] = _snapshot_bn(bb_a)
            bn_before_val["tsci"] = _snapshot_bn(tsci_a)
        return phase == "train" and state["epoch"] == 1 and state["cursor"] == 16

    t_run_a = time.monotonic()
    res_a = loop_a.run(stop_a)
    run_a_wall = time.monotonic() - t_run_a
    stream_a.close()
    need(res_a == "paused" and loop_a.state["updates"] == 3 and loop_a.best_model is not None,
         "Run A pause mismatch")

    for name in bb_init_snap:
        need(torch.equal(bb_init_snap[name]["running_mean"], bn_before_val["bb"][name]["running_mean"])
             and torch.equal(bb_init_snap[name]["num_batches_tracked"], bn_before_val["bb"][name]["num_batches_tracked"])
             and torch.equal(bn_before_val["bb"][name]["running_mean"], bn_after_val["bb"][name]["running_mean"]),
             f"Backbone BN mutated: {name}")
    for name in tsci_init_snap:
        need(bn_before_val["tsci"][name]["num_batches_tracked"].item() == 24
             and torch.equal(bn_before_val["tsci"][name]["running_mean"], bn_after_val["tsci"][name]["running_mean"])
             and torch.equal(bn_before_val["tsci"][name]["num_batches_tracked"], bn_after_val["tsci"][name]["num_batches_tracked"]),
             f"TSCI BN train/val invariant violated: {name}")

    payload_a_u3 = torch.load(ckpt_a, map_location="cpu", weights_only=True)
    run_a_peak_alloc = int(torch.cuda.max_memory_allocated())
    run_a_peak_resv = int(torch.cuda.max_memory_reserved())
    train_fetch_waits = list(loop_a.fetch_wait_sec["train"])
    val_fetch_waits = list(loop_a.fetch_wait_sec["validation"])
    del model_a, loop_a, stream_a, bb_a, tsci_a
    gc.collect()
    torch.cuda.empty_cache()

    # RUN B (2 updates: resumed from non-empty best_model -> Ep2 [16] compared 6/6 vs Run A, then tail=8 + Ep2 val)
    ckpt_b = tmp_dir / "run_b.pt"
    shutil.copy2(ckpt_ep1_copy, ckpt_b)
    model_b, _ = initialized("aca")
    model_b = model_b.to("cuda")
    loop_b_holder = {}
    stream_b = cli.ClaheOnlyEpochStream(datasets, eng_plan, lambda: loop_b_holder["loop"].state, workers=2)
    loop_b = BoundedClaheOnlyEngLoop(model_b, eng_plan, stream_b, ckpt_b, "clahe_rd_a", ledger, "runB_p1")
    loop_b_holder["loop"] = loop_b
    loop_b.resume()
    res_b1 = loop_b.run(lambda ph, st, _s: ph == "train" and st["epoch"] == 1 and st["cursor"] == 16)
    stream_b.close()
    need(res_b1 == "paused" and loop_b.state["updates"] == 3, "Run B p1 pause mismatch")
    payload_b_u3 = torch.load(ckpt_b, map_location="cpu", weights_only=True)

    resume_eq = {
        "model": tree_equal(payload_a_u3["model"], payload_b_u3["model"]),
        "optimizer": tree_equal(payload_a_u3["optimizer"], payload_b_u3["optimizer"]),
        "rng": tree_equal(payload_a_u3["rng"], payload_b_u3["rng"]),
        "cuda_rng": tree_equal(payload_a_u3["cuda_rng"], payload_b_u3["cuda_rng"]),
        "state": payload_a_u3["state"] == payload_b_u3["state"],
        "best_model": tree_equal(payload_a_u3["best_model"], payload_b_u3["best_model"]),
    }
    need(all(resume_eq.values()), f"6/6 resume equivalence failed: {resume_eq}")
    del model_b, loop_b, stream_b
    gc.collect()
    torch.cuda.empty_cache()

    model_b2, _ = initialized("aca")
    model_b2 = model_b2.to("cuda")
    loop_b2_holder = {}
    stream_b2 = cli.ClaheOnlyEpochStream(datasets, eng_plan, lambda: loop_b2_holder["loop"].state, workers=2)
    loop_b2 = BoundedClaheOnlyEngLoop(model_b2, eng_plan, stream_b2, ckpt_b, "clahe_rd_a", ledger, "runB_p2")
    loop_b2_holder["loop"] = loop_b2
    loop_b2.resume()
    res_b2 = loop_b2.run()
    stream_b2.close()
    need(res_b2 == "completed" and loop_b2.state["epoch"] == 2 and loop_b2.state["updates"] == 4,
         "Run B p2 completion mismatch")
    need(ledger.data["updates_committed"] == PLANNED_UPDATES, "Unexpected total updates")

    overall_peak_alloc = int(torch.cuda.max_memory_allocated())
    overall_peak_resv = int(torch.cuda.max_memory_reserved())

    # Resume rejection checks via shared verify_checkpoint_identity (0 GPU updates)
    def verify_rej(tamper_fn, name):
        bp = tmp_dir / f"bad_{name}.pt"
        p = torch.load(ckpt_ep1_copy, map_location="cpu", weights_only=True)
        tamper_fn(p)
        torch.save(p, bp)
        bm, br = state_dict_sha(model_b2.state_dict()), core.capture_rng()
        bl = BoundedClaheOnlyEngLoop(model_b2, eng_plan, lambda _s, _i: None, bp, "clahe_rd_a", ledger, "bad")
        rejected = False
        try:
            bl.resume()
        except ValueError:
            rejected = True
        need(rejected and state_dict_sha(model_b2.state_dict()) == bm and tree_equal(br, core.capture_rng()),
             f"Rejection check failed: {name}")
        return True

    rej_checks = {
        "wrong_policy_sha": verify_rej(lambda p: p.__setitem__("preprocessing_policy_sha256", "0" * 64), "policy"),
        "bypass_mode": verify_rej(lambda p: p.__setitem__("preprocessing_mode", "bypass"), "bypass"),
        "median_clahe_mode": verify_rej(lambda p: p.__setitem__("preprocessing_mode", "median_clahe"), "median_clahe"),
        "historical_missing_keys": verify_rej(
            lambda p: [p.pop(k, None) for k in ("preprocessing_version", "preprocessing_policy_sha256", "preprocessing_mode")],
            "hist",
        ),
        "tampered_plan_sha": verify_rej(lambda p: p.__setitem__("plan_sha256", "f" * 64), "plan_sha"),
    }

    del model_b2, loop_b2, stream_b2
    gc.collect()
    torch.cuda.empty_cache()

    shutil.rmtree(tmp_dir)
    need(not tmp_dir.exists() and not cli.RUN.exists(), "Cleanup failed")

    report = {
        "status": "PASS_BOUNDED_GPU_READINESS",
        "elapsed_total_sec": float(time.monotonic() - t_all),
        "at_taiwan": rt.now(),
        "policy_sha256": preproc.POLICY_SHA,
        "preprocessing_version": preproc.VERSION,
        "preprocessing_mode": cli.CANONICAL_MODE,
        "optimizer_updates_planned": PLANNED_UPDATES,
        "optimizer_updates_hard_cap": MAX_UPDATES_HARD_CAP,
        "optimizer_updates_total": ledger.data["updates_committed"],
        "gpu_ledger_path": str(out_dir / "gpu_ledger.json"),
        "formal_training_started": False,
        "formal_run_untouched": not cli.RUN.exists(),
        "temporary_checkpoints_removed": not tmp_dir.exists(),
        "idle_gpu_processes_at_start": observed_gpu_procs,
        "runtime_current": cur_runtime,
        "runtime_vs_historical_control": runtime_diff,
        "resource_scope": {
            "train_clips_used": 24,
            "synthetic_validation_clips_used": 4,
            "real_validation_videos_opened": 0,
            "real_test_videos_opened": 0,
        },
        "checks": {
            "fresh_init_deterministic": True,
            "fresh_init_state_dict_sha256": init_sha1,
            "fresh_init_provenance": init_ev,
            "backbone_bn_frozen_in_train_and_val": True,
            "tsci_bn_momentum": tsci_momentums,
            "tsci_bn_updates_in_train_only_not_val": True,
            "micro1_effective16_tail8_verified": True,
            "fp32_tf32_off_amp_off_deterministic_on": True,
            "continuous_vs_resumed_nonempty_best_6of6": resume_eq,
            "resume_rejection_checks_shared_verifier": rej_checks,
        },
        "gpu_memory_and_timing": {
            "run_a_peak_allocated_mib": round(run_a_peak_alloc / (1024 ** 2), 2),
            "run_a_peak_reserved_mib": round(run_a_peak_resv / (1024 ** 2), 2),
            "overall_readiness_peak_allocated_mib": round(overall_peak_alloc / (1024 ** 2), 2),
            "overall_readiness_peak_reserved_mib": round(overall_peak_resv / (1024 ** 2), 2),
            "run_a_wall_sec_40_train_4_val_microbatches": round(run_a_wall, 3),
            "train_fetch_wait_mean_ms": round(float(np.mean(train_fetch_waits)) * 1000.0, 2),
            "train_fetch_wait_p95_ms": round(float(np.percentile(train_fetch_waits, 95)) * 1000.0, 2),
            "train_fetch_wait_max_ms": round(float(np.max(train_fetch_waits)) * 1000.0, 2),
            "val_synth_fetch_wait_mean_ms": round(float(np.mean(val_fetch_waits)) * 1000.0, 2),
        },
        "code_sha256": cli.package_and_policy_hashes(),
    }
    report_path = out_dir / "readiness_report.json"
    rt.atomic_json(report_path, report)

    mismatched_rt = [k for k, v in runtime_diff.items() if not v["match"]]
    md = [
        "# Section 3.1 `clahe_only` 消融：有上限 GPU Readiness 報告（5/8）",
        "",
        f"- **狀態**：`{report['status']}`（耗時 `{report['elapsed_total_sec']:.2f} s`）",
        f"- **原子 GPU 帳本**：**`{report['optimizer_updates_total']} / {MAX_UPDATES_HARD_CAP}`**（預定 `5` 次、硬上限 `8` 次）",
        f"- **與歷史 8 類對照組 runtime 差異**：`{mismatched_rt if mismatched_rt else '無（100% 一致）'}`",
        f"- **顯存峰值**：Run A `allocated={report['gpu_memory_and_timing']['run_a_peak_allocated_mib']} MiB / reserved={report['gpu_memory_and_timing']['run_a_peak_reserved_mib']} MiB`；全程 `allocated={report['gpu_memory_and_timing']['overall_readiness_peak_allocated_mib']} MiB / reserved={report['gpu_memory_and_timing']['overall_readiness_peak_reserved_mib']} MiB`",
        f"- **Train 資料等待延遲（40 microbatches, `workers=2 spawn`）**：mean `{report['gpu_memory_and_timing']['train_fetch_wait_mean_ms']} ms` / p95 `{report['gpu_memory_and_timing']['train_fetch_wait_p95_ms']} ms`",
        f"- **6/6 中途續訓逐位元一致（non-empty `best_model`）**：`{resume_eq}`",
        f"- **共用 verifier 拒收測試（含 `median_clahe` 與 `bypass`）**：`{rej_checks}`",
    ]
    (out_dir / "REPORT.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(json.dumps({
        "status": report["status"],
        "updates": f"{report['optimizer_updates_total']}/{MAX_UPDATES_HARD_CAP}",
        "overall_peak_alloc_mib": report["gpu_memory_and_timing"]["overall_readiness_peak_allocated_mib"],
        "train_fetch_mean_ms": report["gpu_memory_and_timing"]["train_fetch_wait_mean_ms"],
        "runtime_mismatches": mismatched_rt,
        "report_path": str(report_path),
    }, indent=2))


if __name__ == "__main__":
    run_readiness(OUT_DIR)
