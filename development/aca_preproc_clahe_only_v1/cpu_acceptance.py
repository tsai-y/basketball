"""0-GPU CPU Acceptance for Section 3.1 CLAHE-only (Median removed) ablation.

Strictly 0 GPU (CUDA_VISIBLE_DEVICES=""), 0 real validation/test video opens,
0 real ACA model instances, 0 optimizer updates.

Verifies on the FINAL source code:
  1. Production path genuinely skips Median(3x3), matches independent LAB-L
     CLAHE (3x3, 0.8) reference bit-for-bit, differs from both bypass and
     median_clahe, and bypass reproduces historical tensor_sha256 (4/4).
  2. Stateless equivalence: full-clip N-frame clahe_only then select50 ==
     select50 then clahe_only (clips 01 & 17).
  3. Full synthetic 320x240 BGR train/validation end-to-end parity via REAL
     decode_uniform50_clahe_only -> ClaheOnlyDataset -> ClaheOnlyCollator
     (including adjudicated clip #15 3p1->2p1; test rejected before path access).
  4. ClaheOnlyCollator -> ClaheOnlyTrainingLoop.guarded_fetch -> FixtureLoop._batch
     plus negative batch rejections (bypass, median_clahe, wrong policy SHA, historical).
  5. REAL formal ClaheOnlyTrainingLoop.resume() positive + 5 negative CPU tests
     (including rejecting median_clahe and bypass checkpoints with live state untouched).
  6. ACTUAL EngineeringLoop._run (same _run as ClaheOnlyTrainingLoop) CPU selection
     boundaries (non-improving epoch and exact CE tie both retain Epoch 1 best_model).
  7. DataLoader workers=0 vs workers=2 (spawn, prefetch_factor=2, worker_init,
     independent generator) + ClaheOnlyEpochStream: bitwise-equal & global RNG unchanged.
"""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import copy
import hashlib
import json
import platform
import shutil
import sys
import time
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from development.aca_eight_class_data_v1 import loop_core as core
from development.aca_eight_class_data_v1.gpu_readiness import cpu_tree, equal as tree_equal, worker_init
from development.aca_preproc_v1 import preproc as med_preproc
from development.aca_reconstruction_v2 import engine as eng
from development.adjudicated_input_v1 import adapter as labels
from . import cli
from . import data as pd
from . import preproc

ROOT = Path(__file__).resolve().parents[2]
SOURCE_ROOT = Path("/home/tsai/projects/basketball")
CURRENT = SOURCE_ROOT / "outputs/01_current"
DIAG32 = CURRENT / "input_diagnostic32_20261119_v1"
OUT_DIR = CURRENT / "aca_preproc_clahe_only_cpu_acceptance_20261130_v1"
PROBE_KEYS = ("04", "16", "22", "27")
need = core.need


def sha_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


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


def _run_synthetic_e2e(split, video_id, ref, synth_frames_bgr, mode):
    ds = pd.ClaheOnlyDataset(
        source_root=SOURCE_ROOT, split=split, mode=mode, video_ids=[video_id]
    )
    collate = pd.ClaheOnlyCollator(mode=mode)
    fake_stat = os.stat_result((0o100644, 1, 1, 1, 0, 0, ref["source_size_bytes"], 0, 0, 0))
    with patch.object(pd.baseline, "guarded_source_sha256", return_value=ref["source_sha256"]), \
         patch.object(pd.gate1a, "open_guarded", side_effect=lambda _p: _fake_open_guarded(ref["source_size_bytes"])), \
         patch.object(os, "fstat", return_value=fake_stat), \
         patch.object(cv2, "VideoCapture", side_effect=lambda _p, _b=None: _SyntheticVideoCapture(synth_frames_bgr)):
        item = ds[0]
    batch = collate([item])
    return item, batch


class _TinySelectionModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = nn.Parameter(torch.tensor([1.0], dtype=torch.float32))

    def forward(self, x):
        return x * self.scale


def _test_actual_loop_selection_boundaries(tmp_dir: Path):
    need(cli.ClaheOnlyTrainingLoop._run is eng.EngineeringLoop._run,
         "ClaheOnlyTrainingLoop._run must be identical to EngineeringLoop._run")

    def run_case(name, val_logits_by_epoch, freeze_scale=False):
        mini_plan = {
            "schema": eng.SCHEMA,
            "formal_training_authorized": False,
            "test_enabled": False,
            "variant": "aca",
            "seed": 20261024,
            "max_epochs": 2,
            "patience": 5,
            "effective": 16,
            "checkpoint_every": 25,
            "train_ids": ["t0"],
            "validation_ids": ["v0"],
        }
        model = _TinySelectionModel()
        ckpt = tmp_dir / f"sel_{name}.pt"
        loop_holder = {}
        ep1_snap = {}

        def fetch(split, index):
            ep = loop_holder["loop"].state["epoch"]
            vid = mini_plan[split + "_ids"][index]
            if split == "train":
                x = torch.zeros((1, 8), dtype=torch.float32) if freeze_scale else torch.tensor(
                    [[2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]], dtype=torch.float32
                )
            else:
                x = torch.tensor([val_logits_by_epoch[ep]], dtype=torch.float32)
            return {
                "tensor": x,
                "targets": torch.tensor([0], dtype=torch.long),
                "records": [{"split": split, "video_id": vid}],
            }

        def publish(event, state):
            if event == "checkpoint_committed" and state["epoch"] == 1 and state["cursor"] == 0:
                p = torch.load(ckpt, map_location="cpu", weights_only=True)
                ep1_snap["best_model"] = cpu_tree(p["best_model"])

        loop = eng.EngineeringLoop(model, mini_plan, fetch, ckpt, f"sel_{name}", publish=publish)
        loop_holder["loop"] = loop
        res = loop.run()
        need(res == "completed" and len(loop.state["history"]) == 2, f"Selection case {name} incomplete")
        ce1 = loop.state["history"][0]["validation"]["ce"]
        ce2 = loop.state["history"][1]["validation"]["ce"]
        need(loop.state["best_epoch"] == 1 and loop.state["bad_epochs"] == 1 and loop.state["best_ce"] == ce1,
             f"Selection case {name} wrong selection state")
        need(tree_equal(ep1_snap["best_model"], cpu_tree(loop.best_model)),
             f"Selection case {name} failed to retain Epoch 1 best_model")
        return {"ce_epoch1": ce1, "ce_epoch2": ce2, "best_epoch": 1, "bad_epochs": 1, "ep1_best_retained_bitwise": True}

    non_imp = run_case(
        "non_improving",
        val_logits_by_epoch={
            0: [5.0, -2.0, -2.0, -2.0, -2.0, -2.0, -2.0, -2.0],
            1: [-2.0, 5.0, -2.0, -2.0, -2.0, -2.0, -2.0, -2.0],
        },
        freeze_scale=False,
    )
    need(non_imp["ce_epoch2"] > non_imp["ce_epoch1"], "Expected worse Ep2 CE")

    exact_tie = run_case(
        "exact_tie",
        val_logits_by_epoch={
            0: [3.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            1: [3.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        },
        freeze_scale=True,
    )
    need(exact_tie["ce_epoch2"] == exact_tie["ce_epoch1"], "Expected exact CE tie")
    return {"non_improving_actual_run": non_imp, "exact_tie_actual_run": exact_tie}


def run_acceptance(out_dir: Path):
    cv2.setNumThreads(1)
    torch.set_num_threads(4)
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = out_dir / "_tmp_cpu"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    need(not torch.cuda.is_available(), "CUDA must be disabled for CPU acceptance")

    rev = labels.LabelRevision()
    hist_plan = json.loads(cli.HISTORICAL_CONTROL_PLAN.read_text(encoding="utf-8"))
    need(core.plan_digest(hist_plan) == cli.CONTROL_PLAN_SHA, "Control plan SHA mismatch")
    for rel, expected in hist_plan["code_sha256"].items():
        need(sha_file(ROOT / rel) == expected, f"Historical control file changed: {rel}")

    # In-memory plan base matching formal schema (0 nvidia-smi)
    plan_base = copy.deepcopy(hist_plan)
    plan_base.update(
        execution_schema=cli.EXECUTION_SCHEMA,
        historical_control_run=str(cli.HISTORICAL_CONTROL_RUN),
        historical_control_plan_sha256=cli.CONTROL_PLAN_SHA,
        preprocessing=copy.deepcopy(preproc.POLICY),
        preprocessing_version=preproc.VERSION,
        preprocessing_policy_sha256=preproc.POLICY_SHA,
        preprocessing_mode=cli.CANONICAL_MODE,
        input_contract_sha256=None,
        fixed_uniform_tensor_match_claimed=False,
        pixel_contract_parent_sha256=labels.f.CONTRACT_SHA256,
        allowed_run_directory=str(cli.RUN),
    )

    # 0. Unit guards: clipLimit<=0 rejected, median_clahe mode rejected, test split rejected, no mutation/RNG drift
    def expect_reject(fn, label):
        try:
            fn()
        except ValueError:
            return True
        raise AssertionError(f"Expected ValueError for {label}")

    rej_clip0 = expect_reject(lambda: preproc._make_clahe(clip_limit=0.0), "clipLimit=0")
    rej_med_mode = expect_reject(lambda: preproc.validate_mode("median_clahe"), "median_clahe mode")
    rej_test = expect_reject(
        lambda: pd.ClaheOnlyDataset(source_root=SOURCE_ROOT, split="test", mode="clahe_only"), "test split"
    )

    rng_snap = core.capture_rng()
    g0 = np.random.default_rng(20261130)
    sf = g0.integers(0, 256, (240, 320, 3), dtype=np.uint8)
    sf_copy = sf.copy()
    for m in preproc.MODES:
        out_f = preproc.apply_bgr_frame(sf, mode=m)
        need(out_f.shape == (240, 320, 3) and out_f.dtype == np.uint8, "Bad frame output")
        need(np.array_equal(sf, sf_copy), "Input mutated in place")
    need(tree_equal(rng_snap, core.capture_rng()), "Single-frame preproc touched global RNG")

    # 1. Probe 4 real train clips (04, 16, 22, 27): skips Median, matches independent CLAHE-only, differs from bypass & median_clahe
    probe_evs = [json.loads((DIAG32 / k / "evidence.json").read_text(encoding="utf-8")) for k in PROBE_KEYS]
    probe_ids = [ev["video_id"] for ev in probe_evs]
    ds_bypass = pd.ClaheOnlyDataset(source_root=SOURCE_ROOT, split="train", mode="bypass", video_ids=probe_ids)
    ds_clahe = pd.ClaheOnlyDataset(source_root=SOURCE_ROOT, split="train", mode="clahe_only", video_ids=probe_ids)

    probe_tensor_shas = {}
    clahe_timing_ms = []
    for idx, (k, ev) in enumerate(zip(PROBE_KEYS, probe_evs)):
        item_b = ds_bypass[idx]
        need(item_b["metadata"]["tensor_sha256"] == ev["tensor_sha256"], f"Bypass mismatch on {k}")

        t_dec = time.perf_counter()
        item_c = ds_clahe[idx]
        clahe_timing_ms.append((time.perf_counter() - t_dec) * 1000.0)

        # Independently compute CLAHE-only (no Median) & Median+CLAHE from saved native 320x240 RGB array
        npy = np.load(DIAG32 / k / "source_frames_rgb.npy", mmap_mode="r")
        sel = ev["selected_indices"]
        nat_bgr = np.stack([cv2.cvtColor(npy[i], cv2.COLOR_RGB2BGR) for i in sel])

        # Independent OpenCV CLAHE-only reference (no medianBlur)
        enh = cv2.createCLAHE(clipLimit=0.8, tileGridSize=(3, 3))
        ref_rgb = []
        for f in nat_bgr:
            lab = cv2.cvtColor(f, cv2.COLOR_BGR2LAB)
            l, a, b = cv2.split(lab)
            bgr_eq = cv2.cvtColor(cv2.merge((enh.apply(l), a, b)), cv2.COLOR_LAB2BGR)
            ref_rgb.append(cv2.resize(cv2.cvtColor(bgr_eq, cv2.COLOR_BGR2RGB), (160, 120), interpolation=cv2.INTER_AREA))
        ref_clahe_tensor = pd.baseline.normalize_rgb(np.stack(ref_rgb))

        # Step 1 median_clahe reference
        med_bgr = med_preproc.apply_bgr_clip(nat_bgr, mode="median_clahe")
        med_rgb = np.stack([cv2.resize(cv2.cvtColor(f, cv2.COLOR_BGR2RGB), (160, 120), interpolation=cv2.INTER_AREA) for f in med_bgr])
        ref_med_tensor = pd.baseline.normalize_rgb(med_rgb)

        need(torch.equal(item_c["tensor"], ref_clahe_tensor), f"Real clahe_only != independent no-median reference on {k}")
        need(not torch.equal(item_c["tensor"], item_b["tensor"]), f"clahe_only matched bypass on {k}")
        need(not torch.equal(item_c["tensor"], ref_med_tensor), f"clahe_only matched median_clahe on {k}")
        need(item_c["metadata"]["preprocessing"]["median_enabled"] is False, "median_enabled must be False")
        probe_tensor_shas[k] = item_c["metadata"]["tensor_sha256"]

    # 2. Stateless equivalence proof on clips 01 & 17 (full N-frame clahe_only then select50 == select50 then clahe_only)
    stateless_checked = []
    for k in ("01", "17"):
        ev = json.loads((DIAG32 / k / "evidence.json").read_text(encoding="utf-8"))
        all_rgb = np.load(DIAG32 / k / "source_frames_rgb.npy")
        all_bgr = np.stack([cv2.cvtColor(f, cv2.COLOR_RGB2BGR) for f in all_rgb])
        sel = list(ev["selected_indices"])
        full_then_sel = preproc.apply_bgr_clip(all_bgr, mode="clahe_only")[sel]
        sel_then_proc = preproc.apply_bgr_clip(all_bgr[sel], mode="clahe_only")
        need(np.array_equal(full_then_sel, sel_then_proc), f"Stateless equivalence failed on {k}")
        stateless_checked.append({"key": k, "total_frames": int(all_rgb.shape[0]), "bitwise_equal": True})

    # 3. Full synthetic 320x240 BGR train/val parity + Collator -> Formal TrainingLoop._batch integration
    g1 = np.random.default_rng(2026113001)
    base_f = g1.integers(10, 245, (240, 320, 3), dtype=np.uint8)
    synth_frames = np.stack([
        np.clip(base_f.astype(np.int16) + ((t * 3) % 21 - 10), 0, 255).astype(np.uint8)
        for t in range(60)
    ])
    val_vid = plan_base["validation_ids"][0]
    val_ref = rev.record(val_vid, "validation")
    train_vid_15 = labels.TARGET
    train_ref_15 = rev.record(train_vid_15, "train")

    _, val_batch = _run_synthetic_e2e("validation", val_vid, val_ref, synth_frames, "clahe_only")
    _, tr_batch = _run_synthetic_e2e("train", train_vid_15, train_ref_15, synth_frames, "clahe_only")
    sel50 = pd.baseline.uniform_indices(60)
    bypass_rgb = np.stack([
        cv2.resize(cv2.cvtColor(synth_frames[i], cv2.COLOR_BGR2RGB), (160, 120), interpolation=cv2.INTER_AREA)
        for i in sel50
    ])
    bypass_tensor = pd.baseline.normalize_rgb(bypass_rgb).unsqueeze(0)
    need(torch.equal(val_batch["tensor"], tr_batch["tensor"]), "Train vs val clahe_only synthetic mismatch")
    need(not torch.equal(val_batch["tensor"], bypass_tensor), "Synthetic val clahe_only matched bypass")
    need(tr_batch["targets"].tolist() == [1] and tr_batch["records"][0]["original_class"] == "3p1"
         and tr_batch["records"][0]["effective_class"] == "2p1", "Sample #15 provenance mismatch")

    train_idx_15 = plan_base["train_ids"].index(train_vid_15)
    synth_map = {("train", train_idx_15): tr_batch, ("validation", 0): val_batch}
    dummy_m = nn.Linear(4, 8)
    dummy_ckpt = tmp_dir / "_unused.pt"
    loop_probe = cli.ClaheOnlyTrainingLoop(
        dummy_m, plan_base, lambda s, i: copy.deepcopy(synth_map[(s, i)]), dummy_ckpt, run_id="probe"
    )
    x_tr, y_tr = loop_probe._batch("train", train_idx_15)
    x_va, y_va = loop_probe._batch("validation", 0)
    need(torch.equal(x_tr, tr_batch["tensor"]) and y_tr.tolist() == [1], "Train _batch mismatch")
    need(torch.equal(x_va, val_batch["tensor"]) and y_va.tolist() == [val_ref["class_id"]], "Val _batch mismatch")

    # Negative batch rejections in guarded_fetch
    def check_batch_reject(name, mutate_fn):
        bad = copy.deepcopy(tr_batch)
        mutate_fn(bad)
        lp = cli.ClaheOnlyTrainingLoop(dummy_m, plan_base, lambda _s, _i: bad, dummy_ckpt, run_id=f"rb_{name}")
        return expect_reject(lambda: lp._batch("train", train_idx_15), f"batch {name}")

    batch_rej = {
        "bypass_batch_rejected": check_batch_reject("bypass", lambda b: b.__setitem__("preprocessing_mode", "bypass")),
        "median_clahe_batch_rejected": check_batch_reject("med", lambda b: b.__setitem__("preprocessing_mode", "median_clahe")),
        "wrong_policy_sha_batch_rejected": check_batch_reject("pol", lambda b: b.__setitem__("preprocessing_policy_sha256", "0" * 64)),
        "historical_batch_rejected": check_batch_reject("hist", lambda b: [b.pop(k, None) for k in list(b) if k.startswith("preprocessing_")]),
    }

    # 4. Formal ClaheOnlyTrainingLoop.resume() positive + 5 negative CPU tests
    torch.manual_seed(5678)
    m_src = nn.Linear(4, 8)
    ckpt_good = tmp_dir / "formal_good.pt"
    lp_src = cli.ClaheOnlyTrainingLoop(m_src, plan_base, lambda _s, _i: None, ckpt_good, run_id="formal_resume_clahe")
    lp_src._save()

    m_ok = nn.Linear(4, 8)
    with torch.no_grad():
        m_ok.weight.fill_(7.0)
        m_ok.bias.fill_(-7.0)
    lp_ok = cli.ClaheOnlyTrainingLoop(m_ok, plan_base, lambda _s, _i: None, ckpt_good, run_id="formal_resume_clahe")
    lp_ok.resume()
    need(tree_equal(cpu_tree(m_src.state_dict()), cpu_tree(m_ok.state_dict())) and lp_ok.started,
         "Positive formal clahe_only resume failed")

    def check_resume_reject(name, tamper_fn):
        bad_p = tmp_dir / f"bad_res_{name}.pt"
        pay = torch.load(ckpt_good, map_location="cpu", weights_only=True)
        tamper_fn(pay)
        torch.save(pay, bad_p)
        ml = nn.Linear(4, 8)
        with torch.no_grad():
            ml.weight.fill_(2.5)
            ml.bias.fill_(-1.25)
        lpb = cli.ClaheOnlyTrainingLoop(ml, plan_base, lambda _s, _i: None, bad_p, run_id="formal_resume_clahe")
        bm, bo, br = cpu_tree(ml.state_dict()), cpu_tree(lpb.optimizer.state_dict()), core.capture_rng()
        need(expect_reject(lpb.resume, f"resume {name}"), f"Resume did not reject {name}")
        need(
            tree_equal(bm, cpu_tree(ml.state_dict()))
            and tree_equal(bo, cpu_tree(lpb.optimizer.state_dict()))
            and tree_equal(br, core.capture_rng())
            and not lpb.started,
            f"Rejected resume {name} mutated live state",
        )
        return True

    resume_res = {
        "valid_payload_accepted_and_restored": True,
        "wrong_top_level_policy_sha_rejected": check_resume_reject(
            "policy_sha", lambda p: p.__setitem__("preprocessing_policy_sha256", "0" * 64)
        ),
        "top_level_bypass_rejected": check_resume_reject(
            "bypass", lambda p: p.__setitem__("preprocessing_mode", "bypass")
        ),
        "top_level_median_clahe_rejected": check_resume_reject(
            "median_clahe", lambda p: p.__setitem__("preprocessing_mode", "median_clahe")
        ),
        "deleted_top_level_preproc_keys_rejected": check_resume_reject(
            "deleted_keys",
            lambda p: [p.pop(k, None) for k in ("preprocessing_version", "preprocessing_policy_sha256", "preprocessing_mode")],
        ),
        "wrong_plan_sha_rejected": check_resume_reject(
            "plan_sha", lambda p: p.__setitem__("plan_sha256", "f" * 64)
        ),
    }

    # 5. Actual EngineeringLoop._run selection boundaries on CPU
    sel_res = _test_actual_loop_selection_boundaries(tmp_dir)

    # 6. DataLoader workers=0 vs workers=2 (spawn, prefetch=2, independent generator) + ClaheOnlyEpochStream + RNG
    collate_c = pd.ClaheOnlyCollator(mode="clahe_only")
    seed = plan_base["seed"]

    r0_b = core.capture_rng()
    dl0 = DataLoader(
        ds_clahe, batch_size=1, shuffle=False, num_workers=0, collate_fn=collate_c,
        worker_init_fn=worker_init, generator=torch.Generator().manual_seed(seed + 100000),
        persistent_workers=False, pin_memory=False, drop_last=False,
    )
    b_w0 = list(dl0)
    need(tree_equal(r0_b, core.capture_rng()), "workers=0 touched global RNG")

    r2_b = core.capture_rng()
    dl2 = DataLoader(
        ds_clahe, batch_size=1, shuffle=False, num_workers=2, collate_fn=collate_c,
        worker_init_fn=worker_init, generator=torch.Generator().manual_seed(seed + 100000),
        persistent_workers=False, pin_memory=False, drop_last=False,
        multiprocessing_context="spawn", prefetch_factor=2,
    )
    b_w2 = list(dl2)
    need(tree_equal(r2_b, core.capture_rng()), "workers=2 spawn touched global RNG")

    need(len(b_w0) == len(b_w2) == 4, "Unexpected probe count")
    for x0, x2 in zip(b_w0, b_w2):
        need(torch.equal(x0["tensor"], x2["tensor"]) and x0["records"] == x2["records"],
             "workers=0 vs workers=2 spawn mismatch")

    mini_plan = copy.deepcopy(plan_base)
    mini_plan["train_ids"] = list(probe_ids)
    st_state = {"epoch": 0, "cursor": 0}
    stream = cli.ClaheOnlyEpochStream({"train": ds_clahe}, mini_plan, lambda: st_state, workers=2)
    order = torch.randperm(4, generator=torch.Generator().manual_seed(seed)).tolist()
    rs_b = core.capture_rng()
    s_batches = [stream("train", idx) for idx in order]
    stream.close()
    need(tree_equal(rs_b, core.capture_rng()), "ClaheOnlyEpochStream touched global RNG")
    for oi, sb in zip(order, s_batches):
        need(torch.equal(sb["tensor"], b_w0[oi]["tensor"]), "ClaheOnlyEpochStream mismatch")

    shutil.rmtree(tmp_dir)
    need(not tmp_dir.exists() and not cli.RUN.exists(), "Cleanup failed")

    code_hashes = cli.package_and_policy_hashes()
    report = {
        "status": "PASS_CLAHE_ONLY_CPU",
        "elapsed_total_sec": float(time.monotonic() - t0),
        "environment": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "opencv_version": cv2.__version__,
            "numpy_version": np.__version__,
            "torch_version": torch.__version__,
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "cuda_available_in_process": bool(torch.cuda.is_available()),
        },
        "policy": preproc.POLICY,
        "policy_sha256": preproc.POLICY_SHA,
        "resource_scope": {
            "unique_real_train_clips_opened": 4,
            "probe_keys": list(PROBE_KEYS),
            "total_real_train_video_decode_calls": 20,
            "decode_call_breakdown": {
                "bypass_reference_check": 4,
                "clahe_only_reference_check": 4,
                "workers_0_clahe_only": 4,
                "workers_2_spawn_clahe_only": 4,
                "epoch_stream_spawn_clahe_only": 4,
            },
            "real_validation_videos_opened": 0,
            "real_test_videos_opened": 0,
            "real_aca_models_instantiated": 0,
            "optimizer_updates": 0,
            "gpu_executions": 0,
            "temporary_checkpoints_removed": not tmp_dir.exists(),
            "formal_run_untouched": not cli.RUN.exists(),
        },
        "timing": {
            "mean_real_decode_clahe_only_ms_per_clip_4probes": round(float(np.mean(clahe_timing_ms)), 2),
        },
        "checks": {
            "clipLimit_zero_rejected": rej_clip0,
            "median_clahe_mode_rejected": rej_med_mode,
            "test_split_rejected_before_path_access": rej_test,
            "skips_median_and_matches_reference": "PASS",
            "bypass_matches_historical_4of4": True,
            "stateless_full_clip_vs_selected50": stateless_checked,
            "synthetic_320x240_train_val_parity": "PASS",
            "batch_negative_rejections": batch_rej,
            "formal_resume_positive_and_negative": "PASS",
            "formal_resume_details": resume_res,
            "actual_loop_selection_boundaries": "PASS",
            "actual_loop_selection_details": sel_res,
            "spawn_prefetch_generator_rng": "PASS",
            "probe_tensor_sha256": probe_tensor_shas,
        },
        "code_sha256": code_hashes,
    }
    report_path = out_dir / "cpu_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    md = [
        "# Section 3.1 `clahe_only` 消融：0-GPU CPU 驗收報告",
        "",
        f"- **狀態**：`{report['status']}`（耗時 `{report['elapsed_total_sec']:.2f} s`，0 GPU、0 真實 validation／test、共 20 次 real train 解碼呼叫來自 4 支固定 probe）",
        f"- **Policy**：`{preproc.VERSION}` (`{preproc.POLICY_SHA}`)",
        "",
        "## 驗收結果（全部 PASS）",
        "1. **跳過 Median 驗證**：4 支實片（`04, 16, 22, 27`）實解碼輸出與獨立無 Median LAB-L CLAHE(`3×3, 0.8`) 參照逐位元一致，且嚴格異於 `bypass` 與 Step 1 的 `median_clahe`；`bypass` 4/4 吻合歷史 `tensor_sha256`；`01`、`17` 驗證無狀態全片等價。",
        "2. **合成 `320×240` BGR 驗證路徑**：`train`（含第 15 支修正樣本）與 `validation` 走過完整真實前處理與 `ClaheOnlyCollator` 輸出逐位元一致；`test` 與 `clipLimit=0.0`、`median_clahe` mode 均拒收。",
        "3. **正式 `ClaheOnlyTrainingLoop.resume()` 正負向測試**：正常 payload 接受並還原；頂層 policy SHA 錯、`bypass`、**`median_clahe`**、刪除頂層鍵、plan SHA 錯皆拒收，且 live model／optimizer／CPU RNG 逐位元未變。",
        "4. **實際 `_run` 選模邊界**：直接驅動 `EngineeringLoop._run` 驗證未改善與同分均保留第 1 輪 `best_model` 逐位元不變。",
        "5. **正式 `spawn` + `prefetch=2` + 獨立 `generator` + 全域 RNG 不變**：`workers=0`、`workers=2 (spawn)` 與 `ClaheOnlyEpochStream` 批次與 metadata 逐位元一致，全域 RNG 零變動。",
    ]
    (out_dir / "REPORT.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(json.dumps({
        "status": report["status"],
        "elapsed_sec": round(report["elapsed_total_sec"], 2),
        "mean_decode_ms": report["timing"]["mean_real_decode_clahe_only_ms_per_clip_4probes"],
        "report_path": str(report_path),
    }, indent=2))


if __name__ == "__main__":
    run_acceptance(OUT_DIR)
