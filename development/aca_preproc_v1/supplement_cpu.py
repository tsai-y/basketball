"""Step 0b 0-GPU CPU Supplement: closes the 3 integration/acceptance gaps and logs Step 0 errata.

Does NOT modify or overwrite `aca_preproc_3_1_cpu_acceptance_20261128_v1`.
Strictly 0 GPU (CUDA_VISIBLE_DEVICES=""), 0 real validation/test video opens, 0 optimizer updates.

Closes:
  Gap 1: PreprocCollator -> PreprocTrainingLoop.guarded_fetch -> FixtureLoop._batch integration
         (including adjudicated clip #15 3p1->2p1 target check and rejection of bypass/wrong policy).
  Gap 2: Full synthetic 320x240 BGR end-to-end validation test running real decode_uniform50_preproc,
         real Median+CLAHE, real INTER_AREA resize, real normalize_rgb, and real PreprocCollator,
         confirming bitwise-equal output between train and validation on identical synthetic frames.
  Gap 3: DataLoader workers=0 vs workers=2 with multiprocessing_context='spawn', prefetch_factor=2,
         worker_init_fn=worker_init, and independent generator (plus PreprocEpochStream), confirming
         bitwise-equal batches and zero global RNG consumption.
"""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import argparse
import copy
import hashlib
import json
import platform
import sys
import time
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader

from development.aca_eight_class_data_v1 import loop_core as core
from development.aca_eight_class_data_v1.gpu_readiness import equal as tree_equal, worker_init
from development.adjudicated_input_v1 import adapter as labels
from . import data as pd
from . import formal_train as ft
from . import preproc

ROOT = Path(__file__).resolve().parents[2]
SOURCE_ROOT = Path("/home/tsai/projects/basketball")
CURRENT = SOURCE_ROOT / "outputs/01_current"
DIAG32 = CURRENT / "input_diagnostic32_20261119_v1"
STEP0_DIR = CURRENT / "aca_preproc_3_1_cpu_acceptance_20261128_v1"
DEFAULT_OUT = CURRENT / "aca_preproc_3_1_cpu_supplement_20261128_v1"
PROBE_KEYS = ("04", "16", "22", "27")
need = pd.need


def sha_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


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


def _fake_open_guarded_and_stat(size_bytes):
    """Create a temporary closed-on-exit pipe fd solely so os.fstat/os.close work without touching any video file."""
    r_fd, w_fd = os.pipe()
    os.close(w_fd)
    return r_fd


def _run_synthetic_e2e_clip(split, video_id, ref, synth_frames_bgr, mode):
    """Run REAL decode_uniform50_preproc -> PreprocAdjudicatedDataset -> PreprocCollator on synthetic 320x240 BGR."""
    ds = pd.PreprocAdjudicatedDataset(
        source_root=SOURCE_ROOT, split=split, mode=mode, video_ids=[video_id]
    )
    collate = pd.PreprocCollator(mode=mode)
    fake_stat_res = os.stat_result((0o100644, 1, 1, 1, 0, 0, ref["source_size_bytes"], 0, 0, 0))
    with patch.object(pd.baseline, "guarded_source_sha256", return_value=ref["source_sha256"]), \
         patch.object(pd.gate1a, "open_guarded", side_effect=lambda _p: _fake_open_guarded_and_stat(ref["source_size_bytes"])), \
         patch.object(os, "fstat", return_value=fake_stat_res), \
         patch.object(cv2, "VideoCapture", side_effect=lambda _p, _b=None: _SyntheticVideoCapture(synth_frames_bgr)):
        item = ds[0]
    batch = collate([item])
    return item, batch


def run_supplement(out_dir: Path):
    cv2.setNumThreads(1)
    torch.set_num_threads(4)
    out_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.monotonic()
    need(not torch.cuda.is_available(), "CUDA must be disabled in Step 0b CPU supplement")

    # Verify original Step 0 artifacts are untouched
    step0_report_path = STEP0_DIR / "cpu_report.json"
    step0_md_path = STEP0_DIR / "REPORT.md"
    step0_report = json.loads(step0_report_path.read_text(encoding="utf-8"))
    need(step0_report["status"] == "PASS_CPU_ONLY" and step0_report["policy_sha256"] == preproc.POLICY_SHA,
         "Original Step 0 report missing or altered")

    rev = labels.LabelRevision()
    hist_plan = json.loads(ft.HISTORICAL_CONTROL_PLAN.read_text(encoding="utf-8"))
    hist_sha = core.plan_digest(hist_plan)
    plan_base = copy.deepcopy(hist_plan)
    plan_base.update(
        execution_schema=ft.EXECUTION_SCHEMA,
        historical_control_run=str(ft.HISTORICAL_CONTROL_RUN),
        historical_control_plan_sha256=hist_sha,
        preprocessing=copy.deepcopy(preproc.POLICY),
        preprocessing_version=preproc.VERSION,
        preprocessing_policy_sha256=preproc.POLICY_SHA,
        preprocessing_mode=ft.CANONICAL_MODE,
        input_contract_sha256=None,
        fixed_uniform_tensor_match_claimed=False,
        pixel_contract_parent_sha256=labels.f.CONTRACT_SHA256,
        allowed_run_directory=str(ft.RUN),
    )

    # =========================================================================
    # GAP 2: Full synthetic 320x240 BGR end-to-end validation & train parity
    # =========================================================================
    g = np.random.default_rng(2026112802)
    # 60 synthetic native 320x240 BGR uint8 frames with varied local structure/gradients
    base_frame = g.integers(10, 245, (240, 320, 3), dtype=np.uint8)
    synth_frames = np.stack([
        np.clip(base_frame.astype(np.int16) + ((t * 3) % 21 - 10), 0, 255).astype(np.uint8)
        for t in range(60)
    ])
    val_vid = plan_base["validation_ids"][0]
    val_ref = rev.record(val_vid, "validation")
    train_vid_15 = labels.TARGET  # adjudicated clip #15 (original 3p1 -> effective 2p1, class_id=1)
    train_ref_15 = rev.record(train_vid_15, "train")

    _, val_batch_31 = _run_synthetic_e2e_clip("validation", val_vid, val_ref, synth_frames, "median_clahe")
    _, tr_batch_31 = _run_synthetic_e2e_clip("train", train_vid_15, train_ref_15, synth_frames, "median_clahe")
    _, val_batch_med = _run_synthetic_e2e_clip("validation", val_vid, val_ref, synth_frames, "median_only")
    _, val_batch_clahe = _run_synthetic_e2e_clip("validation", val_vid, val_ref, synth_frames, "clahe_only")

    # Compute synthetic bypass directly (without claiming historical file reference match)
    sel50 = pd.baseline.uniform_indices(60)
    bypass_rgb = np.stack([
        cv2.resize(cv2.cvtColor(synth_frames[i], cv2.COLOR_BGR2RGB), (160, 120), interpolation=cv2.INTER_AREA)
        for i in sel50
    ])
    bypass_tensor = pd.baseline.normalize_rgb(bypass_rgb).unsqueeze(0)

    # Confirm train and validation produce BIT-FOR-BIT IDENTICAL tensors on identical synthetic 320x240 BGR!
    need(torch.equal(val_batch_31["tensor"], tr_batch_31["tensor"]),
         "Train vs Validation 3.1 tensors differ on identical synthetic 320x240 BGR frames")
    # Confirm real 3.1 preprocessing actually altered pixels vs bypass, median_only, and clahe_only!
    need(not torch.equal(val_batch_31["tensor"], bypass_tensor), "Validation 3.1 matched raw bypass")
    need(not torch.equal(val_batch_31["tensor"], val_batch_med["tensor"]), "Validation 3.1 matched median_only")
    need(not torch.equal(val_batch_31["tensor"], val_batch_clahe["tensor"]), "Validation 3.1 matched clahe_only")
    # Confirm adjudicated sample #15 target mapping preserved (original 3p1 -> effective 2p1, class_id=1)
    need(tr_batch_31["targets"].tolist() == [1]
         and tr_batch_31["binary_targets"].tolist() == [1]
         and tr_batch_31["records"][0]["original_class"] == "3p1"
         and tr_batch_31["records"][0]["effective_class"] == "2p1",
         "Sample #15 adjudicated target provenance mismatch")

    # =========================================================================
    # GAP 1: PreprocCollator -> PreprocTrainingLoop.guarded_fetch -> FixtureLoop._batch
    # =========================================================================
    train_idx_15 = plan_base["train_ids"].index(train_vid_15)
    val_idx_0 = 0
    synthetic_batches = {
        ("train", train_idx_15): tr_batch_31,
        ("validation", val_idx_0): val_batch_31,
    }

    # Tiny 1-parameter dummy CPU model solely to instantiate PreprocTrainingLoop and test guarded_fetch -> _batch
    # (0 forward/backward/optimizer steps, 0 real model instantiation, 0 GPU!)
    dummy_model = torch.nn.Linear(1, 8)
    dummy_ckpt = out_dir / "_unused_dummy_ckpt.pt"
    loop_obj = ft.PreprocTrainingLoop(
        dummy_model,
        plan_base,
        lambda s, i: copy.deepcopy(synthetic_batches[(s, i)]),
        dummy_ckpt,
        run_id="cpu_supplement_probe_only",
    )
    x_tr, y_tr = loop_obj._batch("train", train_idx_15)
    x_va, y_va = loop_obj._batch("validation", val_idx_0)
    need(torch.equal(x_tr, tr_batch_31["tensor"]) and y_tr.tolist() == [1], "Train _batch output mismatch")
    need(torch.equal(x_va, val_batch_31["tensor"]) and y_va.tolist() == [val_ref["class_id"]], "Val _batch output mismatch")
    need(not dummy_ckpt.exists(), "Dummy checkpoint must never be created during CPU probe")

    # Negative guards: bypass batch, wrong policy SHA, historical batch without preproc keys must be rejected
    def expect_reject(fn, label):
        try:
            fn()
        except ValueError:
            return True
        raise AssertionError(f"Expected ValueError for {label}")

    bad_bypass_batch = copy.deepcopy(tr_batch_31)
    bad_bypass_batch["preprocessing_mode"] = "bypass"
    loop_bad_bypass = ft.PreprocTrainingLoop(
        dummy_model, plan_base, lambda _s, _i: bad_bypass_batch, dummy_ckpt, run_id="reject_bypass"
    )
    rej_bypass = expect_reject(lambda: loop_bad_bypass._batch("train", train_idx_15), "bypass batch")

    bad_policy_batch = copy.deepcopy(tr_batch_31)
    bad_policy_batch["preprocessing_policy_sha256"] = "0" * 64
    loop_bad_policy = ft.PreprocTrainingLoop(
        dummy_model, plan_base, lambda _s, _i: bad_policy_batch, dummy_ckpt, run_id="reject_policy"
    )
    rej_policy = expect_reject(lambda: loop_bad_policy._batch("train", train_idx_15), "wrong policy SHA")

    hist_batch = {k: v for k, v in tr_batch_31.items() if not k.startswith("preprocessing_")}
    loop_hist = ft.PreprocTrainingLoop(
        dummy_model, plan_base, lambda _s, _i: hist_batch, dummy_ckpt, run_id="reject_hist"
    )
    rej_hist = expect_reject(lambda: loop_hist._batch("train", train_idx_15), "historical batch")

    bad_plan_bypass = copy.deepcopy(plan_base)
    bad_plan_bypass["preprocessing_mode"] = "bypass"
    rej_plan_bypass = expect_reject(
        lambda: ft.PreprocTrainingLoop(dummy_model, bad_plan_bypass, lambda _s, _i: tr_batch_31, dummy_ckpt, run_id="r"),
        "bypass plan",
    )

    # =========================================================================
    # GAP 3: Formal spawn + prefetch_factor=2 + independent generator + global RNG invariance
    # =========================================================================
    probe_ids = [
        json.loads((DIAG32 / k / "evidence.json").read_text(encoding="utf-8"))["video_id"]
        for k in PROBE_KEYS
    ]
    ds_probe = pd.PreprocAdjudicatedDataset(
        source_root=SOURCE_ROOT, split="train", mode="median_clahe", video_ids=probe_ids
    )
    collate_31 = pd.PreprocCollator(mode="median_clahe")
    seed = plan_base["seed"]

    rng_before_dl0 = core.capture_rng()
    dl0 = DataLoader(
        ds_probe,
        batch_size=1,
        shuffle=False,
        num_workers=0,
        collate_fn=collate_31,
        worker_init_fn=worker_init,
        generator=torch.Generator().manual_seed(seed + 100000),
        persistent_workers=False,
        pin_memory=False,
        drop_last=False,
    )
    batches_w0 = list(dl0)
    rng_after_dl0 = core.capture_rng()
    need(tree_equal(rng_before_dl0, rng_after_dl0), "workers=0 DataLoader consumed global RNG")

    rng_before_dl2 = core.capture_rng()
    dl2 = DataLoader(
        ds_probe,
        batch_size=1,
        shuffle=False,
        num_workers=2,
        collate_fn=collate_31,
        worker_init_fn=worker_init,
        generator=torch.Generator().manual_seed(seed + 100000),
        persistent_workers=False,
        pin_memory=False,
        drop_last=False,
        multiprocessing_context="spawn",
        prefetch_factor=2,
    )
    batches_w2 = list(dl2)
    rng_after_dl2 = core.capture_rng()
    need(tree_equal(rng_before_dl2, rng_after_dl2), "workers=2 spawn DataLoader consumed global RNG")

    need(len(batches_w0) == len(batches_w2) == 4, "Unexpected probe batch count")
    for b0, b2 in zip(batches_w0, batches_w2):
        need(torch.equal(b0["tensor"], b2["tensor"]), "workers=0 vs workers=2(spawn,prefetch=2) tensor mismatch")
        need(torch.equal(b0["targets"], b2["targets"]), "targets mismatch")
        need(b0["records"] == b2["records"], "records metadata mismatch")

    # Also test real PreprocEpochStream (spawn, prefetch_factor=2, independent generator) on the 4 probe clips
    mini_plan = copy.deepcopy(plan_base)
    mini_plan["train_ids"] = list(probe_ids)
    stream_state = {"epoch": 0, "cursor": 0}
    stream = ft.PreprocEpochStream({"train": ds_probe}, mini_plan, lambda: stream_state, workers=2)
    expected_order = torch.randperm(4, generator=torch.Generator().manual_seed(seed)).tolist()
    rng_before_stream = core.capture_rng()
    stream_batches = [stream("train", idx) for idx in expected_order]
    rng_after_stream = core.capture_rng()
    stream.close()
    need(tree_equal(rng_before_stream, rng_after_stream), "PreprocEpochStream consumed global RNG")
    for ord_idx, sb in zip(expected_order, stream_batches):
        need(torch.equal(sb["tensor"], batches_w0[ord_idx]["tensor"]),
             "PreprocEpochStream tensor != workers=0 reference")

    report = {
        "status": "PASS_CPU_SUPPLEMENT",
        "elapsed_total_sec": float(time.monotonic() - t_start),
        "environment": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "opencv_version": cv2.__version__,
            "numpy_version": np.__version__,
            "torch_version": torch.__version__,
            "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "cuda_available_in_process": bool(torch.cuda.is_available()),
        },
        "policy_sha256": preproc.POLICY_SHA,
        "preprocessing_version": preproc.VERSION,
        "step0_preserved_unmodified": {
            "cpu_report_path": str(step0_report_path),
            "cpu_report_sha256": sha_file(step0_report_path),
            "report_md_path": str(step0_md_path),
            "report_md_sha256": sha_file(step0_md_path),
        },
        "resource_scope": {
            "unique_real_train_clips_opened": 4,
            "probe_keys": list(PROBE_KEYS),
            "total_real_train_video_decode_calls": 12,
            "decode_call_breakdown": {
                "workers_0_median_clahe": 4,
                "workers_2_spawn_median_clahe": 4,
                "preproc_epoch_stream_spawn_median_clahe": 4,
            },
            "real_validation_videos_opened": 0,
            "real_test_videos_opened": 0,
            "real_aca_models_instantiated": 0,
            "optimizer_updates": 0,
            "gpu_executions": 0,
        },
        "checks": {
            "gap1_collator_to_loop_batch": "PASS",
            "gap1_details": {
                "batch_keys": sorted(tr_batch_31.keys()),
                "sample15_adjudicated_target_verified": True,
                "train_and_val_loop_batch_passed": True,
                "bypass_batch_rejected": rej_bypass,
                "wrong_policy_sha_rejected": rej_policy,
                "historical_batch_without_preproc_rejected": rej_hist,
                "bypass_plan_rejected": rej_plan_bypass,
            },
            "gap2_synthetic_320x240_validation_e2e": "PASS",
            "gap2_details": {
                "synthetic_frame_shape_bgr": [60, 240, 320, 3],
                "real_decode_preproc_resize_normalize_collate_executed": True,
                "train_vs_validation_bitwise_equal": True,
                "validation_differs_from_bypass": True,
                "validation_differs_from_median_only": True,
                "validation_differs_from_clahe_only": True,
                "real_validation_videos_opened": 0,
            },
            "gap3_spawn_prefetch_generator_rng": "PASS",
            "gap3_details": {
                "workers_0_vs_workers_2_spawn_prefetch2_bitwise_equal": True,
                "preproc_epoch_stream_spawn_prefetch2_bitwise_equal": True,
                "global_rng_unchanged_workers_0": True,
                "global_rng_unchanged_workers_2_spawn": True,
                "global_rng_unchanged_preproc_epoch_stream": True,
                "probe_tensor_sha256": {
                    k: b["records"][0]["metadata"]["tensor_sha256"]
                    for k, b in zip(PROBE_KEYS, batches_w0)
                },
            },
        },
        "step0_errata_and_clarifications": {
            "step0_total_real_decode_calls": {
                "unique_train_clips": 32,
                "total_calls": 116,
                "bypass_calls": 64,
                "median_clahe_calls": 52,
                "explanation": "Step 0 resource_scope reported 32/32 unique clips in the primary loop; counting native-RGB verification (32 bypass) and repeatability/workers probes (20 median_clahe) brings total decode calls to 116 across those same 32 unique train clips.",
            },
            "bright_dark_saturation_definition": "Percentage of individual RGB channel elements equal to 255 (or 0), not whole all-white/all-black pixels.",
            "flicker_definition": "Frame-to-frame difference in whole-image mean LAB L across the 50 sampled frames; influenced by camera motion and cuts, not proof of local temporal flicker reduction.",
            "on_the_fly_timing_claim": "Step 0 CPU cost (~32.39 ms pure / +45.02 ms real decode per clip) supports prioritizing on-the-fly execution; actual GPU training data-wait time will be measured in bounded GPU readiness.",
            "approx_tile_pixels_note": "Integer-division estimate (240//3)*(320//3)=8480, not OpenCV internal padded tile area.",
            "clip04_resized_bright_sat_risk": "Clip 04 resized RGB channel==255 ratio rose from ~0.93% to ~4.49%; retained as an explicit risk observation.",
            "pass_cpu_only_scope": "Engineering/contract acceptance only; NOT a denoising quality or recognition improvement proof.",
        },
        "code_sha256": {
            str(p.relative_to(ROOT)): sha_file(p)
            for p in sorted((ROOT / "development/aca_preproc_v1").glob("*.py"))
        },
    }

    report_path = out_dir / "supplement_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    md = [
        "# Step 0b：Section 3.1 CPU 補驗與更正紀錄",
        "",
        f"- **狀態**：`{report['status']}`（耗時 `{report['elapsed_total_sec']:.2f} s`，0 GPU、0 真實 validation／test 影片、0 optimizer updates）",
        f"- **原始 Step 0 證據保留未覆寫**：`cpu_report.json` (`{report['step0_preserved_unmodified']['cpu_report_sha256']}`)、`REPORT.md` (`{report['step0_preserved_unmodified']['report_md_sha256']}`)",
        "",
        "## 1. 三項缺口補驗結果（全部 PASS）",
        "1. **缺口 ①（Collator → 歷史八類 loop 介面相容）**：`PreprocCollator` 已回傳完整歷史八類 batch 結構（`tensor`, `targets`, `binary_targets`, `records`, 頂層 `data_version` / `label_revision_sha256` / `label_patch_sha256` / `pixel_contract_parent_sha256`）並附加 `preprocessing_*` 身分；已實測通過 `PreprocTrainingLoop.guarded_fetch -> FixtureLoop._batch`（含第 15 支修正樣本 `3p1→2p1` 目標驗證），且明確拒收 `bypass` batch、錯誤 policy SHA、缺 preprocessing 鍵的歷史 batch 與 `bypass` plan。",
        "2. **缺口 ②（完整合成 320×240 BGR 驗證路徑）**：僅模擬底層 `VideoCapture` / `open_guarded` 餵入 60 幀合成 `320×240` BGR uint8 影像，真實執行 `decode_uniform50_preproc` → `Median3 + LAB CLAHE(3×3, 0.8)` → `INTER_AREA` 縮放 → `normalize_rgb` → `PreprocCollator`；確認 `train` 與 `validation` 在相同合成影像上輸出**逐位元一致**，且確實異於 `bypass`、`median_only` 與 `clahe_only`（真實 validation／test 影片開啟數 = `0`）。",
        "3. **缺口 ③（正式 `spawn` + `prefetch_factor=2` + 獨立 `generator` + 全域 RNG 不變）**：在固定 4 支 train probe（`04, 16, 22, 27`）上比對 `workers=0`、`workers=2 (spawn, prefetch_factor=2, worker_init, 獨立 generator)` 及 `PreprocEpochStream`，批次張量與 `records` **全部逐位元一致**，且建立與完整迭代前後 `core.capture_rng()` **零變動**。",
        "",
        "## 2. Step 0 報告更正與名詞收斂（保留原檔未覆寫）",
        "- **Step 0 實解碼呼叫總次數**：實際共計 **116 次呼叫**（`bypass` 64 次、`median_clahe` 52 次，仍全數來自該 32 支不同 train 影片）；本輪 Step 0b 共計 **12 次呼叫**（來自 4 支不同 train probe 影片）。",
        "- **飽和比例定義**：為 RGB 單一通道元素等於 `255`（或 `0`）之比例，非整像素全白／全黑比例；clip 04 縮圖亮飽和通道比例由 `~0.93%` 升至 `~4.49%`，保留為風險紀錄。",
        "- **閃爍定義**：為選定 50 幀間全圖平均 `LAB L` 的相鄰差值，會受鏡頭移動與切鏡影響，不宣稱局部時間閃爍改善。",
        "- **即時處理推論**：CPU 耗時支持優先採 on-the-fly，實際 GPU 訓練之資料等待時間將於有上限 GPU readiness 中量測。",
        "- **`approx_tile_pixels`**：為整除估算值（`8480`），不代表 OpenCV 內部 padding 後之精確 tile 面積。",
        "- **`PASS_CPU_ONLY` 範圍**：僅代表工程與契約驗收通過，不代表去噪畫質或分類辨識改善。",
    ]
    (out_dir / "REPORT.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    print(json.dumps({
        "status": report["status"],
        "elapsed_sec": round(report["elapsed_total_sec"], 2),
        "gap1": report["checks"]["gap1_collator_to_loop_batch"],
        "gap2": report["checks"]["gap2_synthetic_320x240_validation_e2e"],
        "gap3": report["checks"]["gap3_spawn_prefetch_generator_rng"],
        "report_path": str(report_path),
    }, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    run_supplement(args.out)


if __name__ == "__main__":
    main()
