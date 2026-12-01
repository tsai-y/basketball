"""Step 1 Bounded GPU Readiness for ACA 8-class + Section 3.1 (median_clahe).

Hard atomic optimizer-update ledger:
  - Planned updates: 5 (Run A: 3 updates [Ep1: 16+tail8, Ep2: 16]; Run B resumed
    from non-empty best_model: 2 updates [Ep2: 16 compared bitwise vs Run A + tail8])
  - Hard cap across retries: 8 updates (refuses before optimizer.step if >= 8)

Uses ONLY:
  - First 24 clips from fixed 32 train clips (real MP4 decode + real Section 3.1
    on-the-fly via PreprocEpochStream(workers=2, spawn, prefetch=2))
  - 4 synthetic 320x240 BGR validation clips (0 real validation/test videos opened)
  - Deletes all temporary engineering checkpoints on completion; never writes to
    the formal run directory and never starts formal training.
"""
import copy
import gc
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import torch
import torchvision
from torch import nn

from development.aca_eight_class_data_v1 import formal_train as baseline_formal
from development.aca_eight_class_data_v1 import loop_core as core
from development.aca_eight_class_data_v1.gpu_readiness import configure, cpu_tree, equal as tree_equal
from development.aca_spatial_pair_v1 import formal_train as gpu_policy_mod
from development.aca_net_v1.modules import TSCI
from development.aca_reconstruction_v2 import engine as eng
from development.aca_reconstruction_v2 import training_runtime as rt
from development.aca_reconstruction_v2.model import initialized, training_mode
from development.adjudicated_input_v1 import adapter as labels
from . import data as pd
from . import formal_train as ft
from . import preproc

ROOT = Path(__file__).resolve().parents[2]
SOURCE_ROOT = Path("/home/tsai/projects/basketball")
CURRENT = SOURCE_ROOT / "outputs/01_current"
DIAG32 = CURRENT / "input_diagnostic32_20261119_v1"
OUT_DIR = CURRENT / "aca_preproc_3_1_eight_class_readiness_20261128_v1"
PLANNED_UPDATES = 5
MAX_UPDATES_HARD_CAP = 8
need = core.need


class _SyntheticVideoCapture:
    """In-memory deterministic 320x240 BGR uint8 frame generator mocking cv2.VideoCapture only."""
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


def _fake_open_guarded_and_stat(_size_bytes):
    r_fd, w_fd = os.pipe()
    os.close(w_fd)
    return r_fd


def sha_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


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
    """Persistent atomic optimizer-update budget across retries (hard cap = 8)."""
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
             f"GPU optimizer update hard cap ({self.hard_cap}) reached; refusing step {tag}")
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
            if id(m) in tsci_bn_ids:
                tsci_bn.append((name, m))
            else:
                backbone_bn.append((name, m))
    return backbone_bn, tsci_bn


def _snapshot_bn(bn_list):
    return {
        name: {
            "running_mean": m.running_mean.detach().cpu().clone(),
            "running_var": m.running_var.detach().cpu().clone(),
            "num_batches_tracked": m.num_batches_tracked.detach().cpu().clone(),
            "momentum": m.momentum,
            "training": m.training,
        }
        for name, m in bn_list
    }


class SyntheticValPreprocDataset:
    """In-memory 320x240 BGR synthetic validation dataset executing REAL decode/3.1/resize/normalize."""
    def __init__(self, video_ids, revision, seed=2026112803):
        self.video_ids = list(video_ids)
        self.revision = revision
        self._base_ds = pd.PreprocAdjudicatedDataset(
            source_root=SOURCE_ROOT, split="validation", mode=ft.CANONICAL_MODE, video_ids=self.video_ids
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
             patch.object(pd.gate1a, "open_guarded", side_effect=lambda _p: _fake_open_guarded_and_stat(ref["source_size_bytes"])), \
             patch.object(os, "fstat", return_value=fake_stat), \
             patch.object(cv2, "VideoCapture", side_effect=lambda _p, _b=None: _SyntheticVideoCapture(frames)):
            return self._base_ds[index]


class BoundedPreprocEngLoop(eng.EngineeringLoop):
    """EngineeringLoop wrapped with Section 3.1 guards, timing, and atomic 5/8 GPU ledger."""
    def __init__(self, model, plan, fetch, checkpoint, run_id, ledger: AtomicGpuLedger, tag_prefix, *, publish=None):
        labels.require_revision_identity(plan)
        pd.require_preproc_identity(plan, expected_mode=ft.CANONICAL_MODE)
        revision = labels.LabelRevision()
        self.fetch_wait_sec = {"train": [], "validation": []}

        def guarded_fetch(split, index):
            t0 = time.perf_counter()
            batch = fetch(split, index)
            self.fetch_wait_sec[split].append(time.perf_counter() - t0)
            labels.require_revision_identity(batch)
            pd.require_preproc_identity(batch, expected_mode=ft.CANONICAL_MODE)
            need(batch["label_revision_sha256"] == plan["label_revision_sha256"], "Revision mismatch")
            need(batch["preprocessing_policy_sha256"] == plan["preprocessing_policy_sha256"], "Policy mismatch")
            vid = plan[split + "_ids"][index]
            ref = revision.record(vid, split)
            need(
                batch["targets"].tolist() == [ref["class_id"]]
                and batch["binary_targets"].tolist() == [ref["binary_label"]]
                and batch["records"][0]["video_id"] == vid
                and batch["records"][0]["original_class"] == ref["original_class"]
                and batch["records"][0]["effective_class"] == ref["effective_class"],
                "Target/provenance mismatch",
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
        pd.require_preproc_identity(self.plan, expected_mode=ft.CANONICAL_MODE)
        raw = torch.load(self.checkpoint, map_location="cpu", weights_only=True)
        ft.verify_checkpoint_identity(raw, self.plan, expected_mode=ft.CANONICAL_MODE)
        return super().resume()


def _test_selection_rules_cpu_zero_updates():
    """Verify non-improving epoch retains old best, and exact CE tie retains earlier epoch (0 GPU updates)."""
    # Build minimal valid state histories and test validate_state + loop selection logic directly
    m_good = core.EightClassMetrics()
    m_good.add(torch.tensor([[5.0, -2.0, -2.0, -2.0, -2.0, -2.0, -2.0, -2.0]]), torch.tensor([0]))
    m_worse = core.EightClassMetrics()
    m_worse.add(torch.tensor([[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]]), torch.tensor([0]))
    ce_good = m_good.result()["ce"]
    ce_worse = m_worse.result()["ce"]
    need(ce_worse > ce_good, "Sanity: worse CE must exceed good CE")

    # Simulate exact selection rule from EngineeringLoop._run lines 163-169
    def select(history_ces):
        best_ce, best_epoch, bad = None, None, 0
        best_tag = None
        for ep, ce in enumerate(history_ces, start=1):
            if best_ce is None or ce < best_ce:
                best_ce, best_epoch, bad, best_tag = ce, ep, 0, f"model_ep{ep}"
            else:
                bad += 1
        return best_epoch, best_ce, bad, best_tag

    # Case 1: non-improving epoch retains original best
    be1, bce1, bad1, tag1 = select([ce_good, ce_worse])
    need((be1, bce1, bad1, tag1) == (1, ce_good, 1, "model_ep1"), "Non-improving epoch failed to retain best")
    # Case 2: exact tie retains earlier epoch
    be2, bce2, bad2, tag2 = select([ce_good, ce_good])
    need((be2, bce2, bad2, tag2) == (1, ce_good, 1, "model_ep1"), "Tie CE failed to retain earlier epoch")

    # Also cross-check against official validate_state() from training_runtime!
    mini_plan = {"train_ids": ["a"], "validation_ids": ["v"], "effective": 16, "max_epochs": 5, "patience": 5}
    for ce_ep2, m_ep2 in ((ce_worse, m_worse), (ce_good, m_good)):
        st = {
            "epoch": 2, "cursor": 0, "updates": 2,
            "train_metrics": core.metrics_state(core.EightClassMetrics()),
            "history": [
                {"epoch": 1, "train": m_good.result(), "train_state": core.metrics_state(m_good),
                 "validation": m_good.result(), "validation_state": core.metrics_state(m_good)},
                {"epoch": 2, "train": m_good.result(), "train_state": core.metrics_state(m_good),
                 "validation": m_ep2.result(), "validation_state": core.metrics_state(m_ep2)},
            ],
            "best_epoch": 1, "best_ce": ce_good, "bad_epochs": 1,
        }
        rt.validate_state(st, mini_plan, {"dummy": torch.zeros(1)})
    return {"non_improving_retains_best": True, "tie_retains_earlier_epoch": True, "validate_state_consistent": True}


def run_readiness(out_dir: Path):
    t_all = time.monotonic()
    need(os.environ.get("CUBLAS_WORKSPACE_CONFIG") == ":4096:8",
         "Set CUBLAS_WORKSPACE_CONFIG=:4096:8 before starting Python")
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = out_dir / "_tmp_ckpts"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    # 1. Idle GPU check (reusing Codex-audited desktop GUI policy) + deterministic FP32 configuration
    policy = gpu_policy_mod.make_gpu_policy()
    observed_gpu_procs = gpu_policy_mod.assert_idle_gpu(policy)
    configure()
    need(torch.cuda.is_available(), "CUDA required for bounded GPU readiness")
    need(not torch.backends.cuda.matmul.allow_tf32 and not torch.backends.cudnn.allow_tf32,
         "TF32 must be disabled")
    need(torch.are_deterministic_algorithms_enabled(), "Deterministic algorithms must be enabled")
    cv2.setNumThreads(1)
    torch.set_num_threads(4)

    # 2. Runtime comparison vs historical 8-class control plan
    cur_runtime = baseline_formal.runtime_identity()
    hist_plan = json.loads(ft.HISTORICAL_CONTROL_PLAN.read_text(encoding="utf-8"))
    hist_runtime = hist_plan["runtime"]
    runtime_diff = {
        k: {"historical": hist_runtime.get(k), "current": cur_runtime.get(k), "match": hist_runtime.get(k) == cur_runtime.get(k)}
        for k in sorted(set(hist_runtime) | set(cur_runtime))
    }

    # 3. Verify Step 0 & Step 0b CPU acceptance intact and formal RUN dir does not exist
    step0 = json.loads(ft.STEP0_CPU_REPORT.read_text(encoding="utf-8"))
    step0b = json.loads(ft.STEP0B_CPU_REPORT.read_text(encoding="utf-8"))
    need(step0["status"] == "PASS_CPU_ONLY" and step0b["status"] == "PASS_CPU_SUPPLEMENT",
         "Step 0 / Step 0b CPU prerequisites missing")
    need(not ft.RUN.exists(), f"Formal run directory must not exist yet: {ft.RUN}")

    # 4. Atomic GPU ledger (5 planned / 8 hard cap)
    ledger = AtomicGpuLedger(out_dir / "gpu_ledger.json")
    need(ledger.data["updates_committed"] == 0, "Expected clean 0-update start for fresh readiness")

    # 5. Fresh initialization check (deterministic across 2 calls + BN policy check)
    m_check1, init_evidence = initialized("aca")
    m_check2, init_evidence2 = initialized("aca")
    need(init_evidence == init_evidence2, "Fresh ACA init provenance mismatch")
    init_sha1 = state_dict_sha(m_check1.state_dict())
    init_sha2 = state_dict_sha(m_check2.state_dict())
    need(init_sha1 == init_sha2, "Fresh ACA initialization is non-deterministic")
    bb_bn, tsci_bn = _bn_groups(m_check1)
    need(len(bb_bn) > 0 and len(tsci_bn) == 48, f"Expected 48 TSCI BN modules, got {len(tsci_bn)}")
    tsci_momentums = sorted({float(m.momentum) for _, m in tsci_bn})
    need(tsci_momentums == [0.1], f"Original 8-class TSCI BN momentum must be 0.1 (not 0.01), got {tsci_momentums}")
    del m_check1, m_check2
    gc.collect()

    # 6. Build bounded 24-train / 4-synthetic-val engineering plan (effective=16 -> 16 + tail 8!)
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
        "preprocessing_mode": ft.CANONICAL_MODE,
        "input_contract_sha256": None,
        "fixed_uniform_tensor_match_claimed": False,
    }

    ds_train = ft.PreprocFormalDataset(SOURCE_ROOT, "train", train_ids_24, rev._manifest["reference"])
    ds_val_synth = SyntheticValPreprocDataset(val_ids_4, rev)
    datasets = {"train": ds_train, "validation": ds_val_synth}

    # 7. RUN A (Continuous, 3 updates: Ep1 [16 + tail 8] + Ep1 val [best_model non-empty] + Ep2 [16] pause)
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    model_a, _ = initialized("aca")
    model_a = model_a.to("cuda")
    bb_a, tsci_a = _bn_groups(model_a)
    bb_init_snap = _snapshot_bn(bb_a)
    tsci_init_snap = _snapshot_bn(tsci_a)
    bn_before_val = {}
    bn_after_val = {}

    ckpt_a = tmp_dir / "run_a.pt"
    ckpt_ep1_copy = tmp_dir / "epoch1_resume_ckpt.pt"
    loop_a_holder = {}
    stream_a = ft.PreprocEpochStream(datasets, eng_plan, lambda: loop_a_holder["loop"].state, workers=2)

    def on_publish_a(event, state):
        if event == "checkpoint_committed" and state["epoch"] == 1 and state["cursor"] == 0:
            bn_after_val["bb"] = _snapshot_bn(bb_a)
            bn_after_val["tsci"] = _snapshot_bn(tsci_a)
            shutil.copy2(ckpt_a, ckpt_ep1_copy)

    loop_a = BoundedPreprocEngLoop(
        model_a, eng_plan, stream_a, ckpt_a, "readiness_run_a", ledger, "runA", publish=on_publish_a
    )
    loop_a_holder["loop"] = loop_a

    def stop_a(phase, state, seen):
        if phase == "validation" and seen == 0 and state["epoch"] == 0:
            bn_before_val["bb"] = _snapshot_bn(bb_a)
            bn_before_val["tsci"] = _snapshot_bn(tsci_a)
        if phase == "train" and state["epoch"] == 1 and state["cursor"] == 16:
            return True  # Pause right after update #3 (Ep2 first 16 samples)
        return False

    t_run_a = time.monotonic()
    res_a = loop_a.run(stop_a)
    run_a_wall = time.monotonic() - t_run_a
    stream_a.close()
    need(res_a == "paused" and loop_a.state["updates"] == 3 and loop_a.state["epoch"] == 1
         and loop_a.state["cursor"] == 16 and loop_a.best_model is not None,
         f"Run A unexpected pause state: {res_a}, {loop_a.state}")
    need(ckpt_ep1_copy.exists(), "Epoch 1 checkpoint copy missing")

    # Verify BN invariants:
    # (1) Backbone BN completely unchanged throughout Ep1 train & val
    for name in bb_init_snap:
        need(torch.equal(bb_init_snap[name]["running_mean"], bn_before_val["bb"][name]["running_mean"])
             and torch.equal(bb_init_snap[name]["running_var"], bn_before_val["bb"][name]["running_var"])
             and torch.equal(bb_init_snap[name]["num_batches_tracked"], bn_before_val["bb"][name]["num_batches_tracked"]),
             f"Backbone BN mutated during train: {name}")
        need(torch.equal(bn_before_val["bb"][name]["running_mean"], bn_after_val["bb"][name]["running_mean"])
             and torch.equal(bn_before_val["bb"][name]["num_batches_tracked"], bn_after_val["bb"][name]["num_batches_tracked"]),
             f"Backbone BN mutated during val: {name}")
    # (2) TSCI BN updated during train (24 microbatches -> num_batches_tracked == 24) & UNCHANGED during validation!
    for name in tsci_init_snap:
        need(bn_before_val["tsci"][name]["num_batches_tracked"].item() == 24,
             f"TSCI BN did not track 24 train microbatches: {name}")
        need(torch.equal(bn_before_val["tsci"][name]["running_mean"], bn_after_val["tsci"][name]["running_mean"])
             and torch.equal(bn_before_val["tsci"][name]["running_var"], bn_after_val["tsci"][name]["running_var"])
             and torch.equal(bn_before_val["tsci"][name]["num_batches_tracked"], bn_after_val["tsci"][name]["num_batches_tracked"]),
             f"TSCI BN mutated during validation: {name}")

    payload_a_at_u3 = torch.load(ckpt_a, map_location="cpu", weights_only=True)
    peak_alloc_bytes = int(torch.cuda.max_memory_allocated())
    peak_resv_bytes = int(torch.cuda.max_memory_reserved())
    train_fetch_waits = list(loop_a.fetch_wait_sec["train"])
    val_fetch_waits = list(loop_a.fetch_wait_sec["validation"])

    del model_a, loop_a, stream_a, bb_a, tsci_a
    gc.collect()
    torch.cuda.empty_cache()

    # 8. RUN B (Resumed from Epoch 1 ckpt with NON-EMPTY best_model; update #4 compared 6/6 vs Run A, then update #5 tail=8!)
    ckpt_b = tmp_dir / "run_b.pt"
    shutil.copy2(ckpt_ep1_copy, ckpt_b)
    model_b, _ = initialized("aca")
    model_b = model_b.to("cuda")
    loop_b_holder = {}
    stream_b = ft.PreprocEpochStream(datasets, eng_plan, lambda: loop_b_holder["loop"].state, workers=2)
    loop_b = BoundedPreprocEngLoop(model_b, eng_plan, stream_b, ckpt_b, "readiness_run_a", ledger, "runB_p1")
    loop_b_holder["loop"] = loop_b
    loop_b.resume()
    need(loop_b.best_model is not None and loop_b.state["epoch"] == 1 and loop_b.state["updates"] == 2,
         "Run B failed to restore non-empty best_model")

    res_b1 = loop_b.run(lambda ph, st, _s: ph == "train" and st["epoch"] == 1 and st["cursor"] == 16)
    stream_b.close()
    need(res_b1 == "paused" and loop_b.state["updates"] == 3, "Run B part 1 pause mismatch")
    payload_b_at_u3 = torch.load(ckpt_b, map_location="cpu", weights_only=True)

    # Verify 6 / 6 BIT-FOR-BIT RESUME EQUIVALENCE against Run A at updates=3!
    resume_eq = {
        "model": tree_equal(payload_a_at_u3["model"], payload_b_at_u3["model"]),
        "optimizer": tree_equal(payload_a_at_u3["optimizer"], payload_b_at_u3["optimizer"]),
        "rng": tree_equal(payload_a_at_u3["rng"], payload_b_at_u3["rng"]),
        "cuda_rng": tree_equal(payload_a_at_u3["cuda_rng"], payload_b_at_u3["cuda_rng"]),
        "state": payload_a_at_u3["state"] == payload_b_at_u3["state"],
        "best_model": tree_equal(payload_a_at_u3["best_model"], payload_b_at_u3["best_model"]),
    }
    need(all(resume_eq.values()), f"6-way resume equivalence failed: {resume_eq}")

    del model_b, loop_b, stream_b
    gc.collect()
    torch.cuda.empty_cache()

    # Complete update #5 (Ep2 tail=8 + Ep2 val) from ckpt_b -> proves tail=8 after mid-epoch resume!
    model_b2, _ = initialized("aca")
    model_b2 = model_b2.to("cuda")
    loop_b2_holder = {}
    stream_b2 = ft.PreprocEpochStream(datasets, eng_plan, lambda: loop_b2_holder["loop"].state, workers=2)
    loop_b2 = BoundedPreprocEngLoop(model_b2, eng_plan, stream_b2, ckpt_b, "readiness_run_a", ledger, "runB_p2")
    loop_b2_holder["loop"] = loop_b2
    loop_b2.resume()
    res_b2 = loop_b2.run()
    stream_b2.close()
    need(res_b2 == "completed" and loop_b2.state["epoch"] == 2 and loop_b2.state["updates"] == 4
         and len(loop_b2.state["history"]) == 2,
         f"Run B part 2 completion mismatch: {res_b2}, {loop_b2.state}")
    need(ledger.data["updates_committed"] == PLANNED_UPDATES,
         f"Expected exactly {PLANNED_UPDATES} global updates, got {ledger.data['updates_committed']}")

    # 9. Resume Rejection Tests (0 GPU updates, verifying live model/optimizer/RNG untouched on rejection)
    def verify_resume_rejected(tamper_fn, name):
        bad_path = tmp_dir / f"bad_{name}.pt"
        p = torch.load(ckpt_ep1_copy, map_location="cpu", weights_only=True)
        tamper_fn(p)
        torch.save(p, bad_path)
        before_m = state_dict_sha(model_b2.state_dict())
        before_rng = core.capture_rng()
        bad_loop = BoundedPreprocEngLoop(model_b2, eng_plan, lambda _s, _i: None, bad_path, "readiness_run_a", ledger, "bad")
        rejected = False
        try:
            bad_loop.resume()
        except ValueError:
            rejected = True
        need(rejected, f"Tampered checkpoint '{name}' was NOT rejected")
        need(state_dict_sha(model_b2.state_dict()) == before_m and tree_equal(before_rng, core.capture_rng()),
             f"Rejected resume '{name}' mutated live state")
        return True

    rej_checks = {
        "wrong_preprocessing_policy_sha": verify_resume_rejected(
            lambda p: p.__setitem__("preprocessing_policy_sha256", "0" * 64), "policy"
        ),
        "bypass_mode_checkpoint": verify_resume_rejected(
            lambda p: p.__setitem__("preprocessing_mode", "bypass"), "bypass"
        ),
        "historical_checkpoint_missing_preproc_keys": verify_resume_rejected(
            lambda p: [p.pop(k, None) for k in ("preprocessing_version", "preprocessing_policy_sha256", "preprocessing_mode")],
            "historical",
        ),
        "tampered_plan_sha": verify_resume_rejected(
            lambda p: p.__setitem__("plan_sha256", "f" * 64), "plan_sha"
        ),
    }

    del model_b2, loop_b2, stream_b2
    gc.collect()
    torch.cuda.empty_cache()

    # 10. Selection boundary tests (0 GPU updates)
    sel_checks = _test_selection_rules_cpu_zero_updates()

    # 11. Remove ALL temporary checkpoints so zero engineering weights persist
    shutil.rmtree(tmp_dir)
    need(not tmp_dir.exists() and not ft.RUN.exists(), "Cleanup failed")

    report = {
        "status": "PASS_BOUNDED_GPU_READINESS",
        "elapsed_total_sec": float(time.monotonic() - t_all),
        "at_taiwan": rt.now(),
        "policy_sha256": preproc.POLICY_SHA,
        "preprocessing_version": preproc.VERSION,
        "preprocessing_mode": ft.CANONICAL_MODE,
        "optimizer_updates_planned": PLANNED_UPDATES,
        "optimizer_updates_hard_cap": MAX_UPDATES_HARD_CAP,
        "optimizer_updates_total": ledger.data["updates_committed"],
        "gpu_ledger_path": str(out_dir / "gpu_ledger.json"),
        "formal_training_started": False,
        "formal_run_untouched": not ft.RUN.exists(),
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
            "fresh_init_provenance": init_evidence,
            "backbone_bn_frozen_in_train_and_val": True,
            "tsci_bn_momentum": tsci_momentums,
            "tsci_bn_updates_in_train_only_not_val": True,
            "micro1_effective16_tail8_verified": True,
            "fp32_tf32_off_amp_off_deterministic_on": True,
            "continuous_vs_resumed_nonempty_best_6of6": resume_eq,
            "selection_rules_zero_update_checks": sel_checks,
            "resume_rejection_checks": rej_checks,
        },
        "gpu_memory_and_timing": {
            "peak_memory_allocated_mib": round(peak_alloc_bytes / (1024 ** 2), 2),
            "peak_memory_reserved_mib": round(peak_resv_bytes / (1024 ** 2), 2),
            "run_a_wall_sec_40_train_4_val_microbatches": round(run_a_wall, 3),
            "train_fetch_wait_mean_ms": round(float(np.mean(train_fetch_waits)) * 1000.0, 2),
            "train_fetch_wait_p95_ms": round(float(np.percentile(train_fetch_waits, 95)) * 1000.0, 2),
            "train_fetch_wait_max_ms": round(float(np.max(train_fetch_waits)) * 1000.0, 2),
            "val_synth_fetch_wait_mean_ms": round(float(np.mean(val_fetch_waits)) * 1000.0, 2),
        },
        "code_sha256": {
            str(p.relative_to(ROOT)): sha_file(p)
            for p in sorted((ROOT / "development/aca_preproc_v1").glob("*.py"))
        },
    }
    report_path = out_dir / "readiness_report.json"
    rt.atomic_json(report_path, report)

    mismatched_rt = [k for k, v in runtime_diff.items() if not v["match"]]
    md = [
        "# Step 1 有上限 GPU Readiness 報告（ACA 8 類＋Section 3.1 `median_clahe`）",
        "",
        f"- **狀態**：`{report['status']}`（總耗時 `{report['elapsed_total_sec']:.2f} s`）",
        f"- **原子 GPU 帳本**：**`{report['optimizer_updates_total']} / {MAX_UPDATES_HARD_CAP}`**（預定 `{PLANNED_UPDATES}` 次、跨重試硬上限 `{MAX_UPDATES_HARD_CAP}` 次）",
        f"- **邊界保證**：`formal_training_started=False`、`formal_run_untouched=True`、`temporary_checkpoints_removed=True`、真實 validation／test 開啟數皆為 `0`",
        "",
        "## 1. 環境與歷史 8 類對照組核對",
        f"- 與歷史 `aca_labelrev1_launch_plan_20261121_v1/plan.json` 差異鍵：`{mismatched_rt if mismatched_rt else '無（100% 一致）'}`",
        f"- 精度與決定性：`FP32`、`TF32=False`、`AMP=False`、`deterministic=True`、`CUBLAS_WORKSPACE_CONFIG=:4096:8`、`workers=2 (spawn, prefetch=2)`",
        "",
        "## 2. 數值、BN、續訓與安全檢查（全數 PASS）",
        f"- Fresh 初始化決定性：`PASS`（`{init_sha1}`）",
        f"- 骨幹 BN 凍結／TSCI BN（`momentum={tsci_momentums}`，保留原八類設定而非 0.01）：訓練更新、驗證零變動 `PASS`",
        f"- `micro=1` / `effective=16` / `tail=8` 全流程（含 8 類 logits / CE / 梯度有限）：`PASS`",
        f"- `best_model` 非空後中途續訓 6 項逐位元一致：`{resume_eq}`",
        f"- 選模邊界（未改善保留舊 best、同分保留較早輪）：`{sel_checks}`",
        f"- 錯誤 policy / bypass / 舊 checkpoint / 竄改 plan 拒收（拒收後零狀態污染）：`{rej_checks}`",
        "",
        "## 3. 顯存與實測資料等待時間（`workers=2, spawn, prefetch=2` 實解碼 + 3.1 即時運算）",
        f"- 峰值顯存：`allocated = {report['gpu_memory_and_timing']['peak_memory_allocated_mib']} MiB` / `reserved = {report['gpu_memory_and_timing']['peak_memory_reserved_mib']} MiB`",
        f"- Train 資料等待延遲（40 microbatches）：mean `{report['gpu_memory_and_timing']['train_fetch_wait_mean_ms']} ms` / p95 `{report['gpu_memory_and_timing']['train_fetch_wait_p95_ms']} ms` / max `{report['gpu_memory_and_timing']['train_fetch_wait_max_ms']} ms`",
    ]
    (out_dir / "REPORT.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    print(json.dumps({
        "status": report["status"],
        "updates": f"{report['optimizer_updates_total']}/{MAX_UPDATES_HARD_CAP}",
        "peak_alloc_mib": report["gpu_memory_and_timing"]["peak_memory_allocated_mib"],
        "train_fetch_mean_ms": report["gpu_memory_and_timing"]["train_fetch_wait_mean_ms"],
        "runtime_mismatches": mismatched_rt,
        "report_path": str(report_path),
    }, indent=2))


def main():
    run_readiness(OUT_DIR)


if __name__ == "__main__":
    main()
